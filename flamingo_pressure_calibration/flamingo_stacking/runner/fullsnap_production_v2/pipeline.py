"""Full-particle L1_m9 extraction with explicit ownership, units and restart rules (schema 5, v2 runner).

v2 (2026-11-18, BB H2_production_v2) changes against fullsnap_production:
  * measured-halo floor log_mass_min = 11.7 (M200c >= 5e11 Msun); the painted-neighbour
    competitor census for A2-ii stays M200c >= paint_mass_min_Msun = 6.6e12 Msun;
  * X-ray-weighted shell sums (sum L_X, sum L_X n_e, sum L_X T) over the hot phase
    (SFR <= 0, T >= 1e5 K) of the retained (not recently AGN-heated) gas, one named band;
  * the extraction identity also records SOAP version/git hash, the AGN heating window,
    the membership source, the X-ray band metadata and library versions (T12a);
  * file tasks read every cell once and keep scratch rows only for haloes that are still
    "open" (a slot is released after the halo's last cell in this file), bounded by
    scratch_batch_GiB; passes over halo subsets are used only if the open set would not fit.
    Per-halo cell order and therefore every summed value are unchanged.
Schema 4 (2026-11-24, BB V1_v2_xray_grid_update): a fourth X-ray sum, sum L_X n_e T, so that the
X-ray-weighted pressure P_X = k_B sum(L_X n_e T) / sum(L_X) is exact (user 2026-11-24: "x-ray weighting:
Yes, it is completely different, but save it anyways"). The first three X-ray sums are unchanged.
The six production quantities and both smoothing histograms are computed by the unchanged
accumulate() statements.
Schema 5 (2026-11-25, BB S5_schema5; user decisions 'X-ray sums' and 'Per-shell particle-noise sums' of
DECISIONS_20261116.md "Added 2026-11-25 (second block)"):
  * X-ray sums: sum L_X T is dropped ("Temperature is not needed in this case, nor luminosity alone"); kept are
    sum L_X, sum L_X n_e and sum L_X n_e T, computed by the unchanged statements (bitwise the schema-4 columns 0, 1, 3);
  * new per-halo noise sums `noise_sums` (A2-ii side, binding class, phase, 2, storage shell): for a halo-shell cell
    S2_y = sum_p y_p^2 [physical Mpc^4] and S2_e = sum_p N_e,p^2 [dimensionless], over exactly the particles p that enter
    the production sums sum_p y_p and sum_p N_e,p of that cell (y_p = ComptonYParameters [physical Mpc^2],
    N_e,p = n_e,p m_p / rho_p). They give the particle (Poisson) noise variance of a shell sum, Var(sum_p q_p) ~ S2_q, for
    the noise correction of the Lau+25 covariance in post-processing (postrules.noise_covariance). Six sums and both
    histograms come from the unchanged accumulate() statements (the two new bincounts are separate).

This is the current B32-cut route. The older fullsnap_calibration runner is
retained for its historical reference tests. Its I/O and cell geometry are
reused read-only; its sampling, fit masks and paint-to-4R export are not used.

Each file task writes per-halo LINEAR sums. No ratios or particle dumps are
stored. Work arrays live in node-local scratch, with one file task at a time
by default. A killed task is restarted; finished, hash-matching tasks resume.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time

import h5py
import numpy as np
import psutil
from scipy.constants import Boltzmann
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent/'fullsnap_calibration'
sys.path.insert(0, str(LEGACY))
import common as C
import flamingo_io as F
from catalogue_stage import sphere_cells, csr_map
import physics as P
import xray_io as X

QUANTITIES = ['count', 'mass_Msun', 'volume_Mpc3', 'y_Mpc2', 'electrons', 'electron_kT_J']
AXES = {'a2ii': ['kept', 'given_away'], 'binding': ['own_host_bound', 'other_host_bound', 'unbound'],
        'phase': ['not_recent_AGN'], 'quantities': QUANTITIES}
# Schema 5 (BB S5_schema5): sum L_X T dropped (user 2026-11-25); the three kept sums are the schema-4 columns 0, 1, 3.
XRAY_QUANTITIES = ['LX_erg_s', 'LX_ne_erg_s_per_Mpc3', 'LX_ne_T_erg_s_K_per_Mpc3']
XRAY_AXES = {'a2ii': AXES['a2ii'], 'binding': AXES['binding'], 'phase': ['not_recent_AGN_hot_xray_phase'],
             'quantities': XRAY_QUANTITIES}
# Schema 5: per-halo per-shell sums of squared particle contributions of the production y and electron sums.
NOISE_QUANTITIES = ['S2_y_Mpc4', 'S2_electrons']
NOISE_AXES = {'a2ii': AXES['a2ii'], 'binding': AXES['binding'], 'phase': AXES['phase'], 'quantities': NOISE_QUANTITIES}
NOISE_UNITS = ('S2_y_Mpc4 = sum_p y_p^2 with y_p = ComptonYParameters [physical Mpc^2], so physical Mpc^4; '
               'S2_electrons = sum_p N_e,p^2 with N_e,p = n_e,p m_p / rho_p [electrons], dimensionless; '
               'over exactly the particles of the matching sums[..., 3, :] (y_Mpc2) and sums[..., 4, :] (electrons) cell')
SCRATCH_PREFIXES = ('/tmp', '/scratch', '/local', '/var/tmp', '/data1')
_IDENTITY_CACHE = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=C.json_default)+'\n')
    temporary.replace(path)


def guard():
    """Called repeatedly inside work loops, in addition to the process-tree guard."""
    free = psutil.virtual_memory().available/2**30
    if free < 5:
        raise RuntimeError(f'Available memory {free:.2f} GiB < 5 GiB: checkpointed tasks retained')
    host = socket.gethostname().lower()
    if not any(name in host for name in ['maas', 'idark', 'luhpc', 'strw']):
        raise RuntimeError('Particle work runs on maas/idark/luhpc, not the laptop')
    if 'maas' in host and os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise RuntimeError('maas work must be launched through guarded_run.py at nice 19')


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('schema_version') != 5:
        raise ValueError('fullsnap_production_v2 implements extraction schema 5 only '
                         '(schema 4 without sum L_X T, plus per-shell noise sums S2 of y and N_e)')
    if not (1 <= cfg['workers'] <= 8):
        raise ValueError('Use between one and eight maas workers')
    if cfg['physical_cut'] != 'B32_host_bound_over_all':
        raise ValueError('This runner implements the current B32 physical-cut contract')
    if cfg.get('agn_selection') != 'not_recent_AGN':
        raise ValueError('The current schema retains only the requested not_recent_AGN selection')
    import truncation
    truncation.references(cfg)
    if cfg.get('pool_sparse_tail'):
        raise ValueError('Preserve original mass bins for fixed cuts; pooling requires an explicit new policy')
    if 10**cfg['log_mass_min'] > cfg['paint_mass_min_Msun']:
        raise ValueError('Every painted competitor must also be a measured halo')
    xr = cfg['xray']
    if xr['quantities'] != XRAY_QUANTITIES or xr['hot_phase']['sfr_max'] != 0.0 or xr['hot_phase']['temperature_min_K'] != 1e5:
        raise ValueError('X-ray quantities/phase must match the schema-5 definition (B24 hot phase; no sum L_X T)')
    if (cfg.get('noise_sums') or {}).get('quantities') != NOISE_QUANTITIES:
        raise ValueError('config noise_sums.quantities must match the schema-5 definition (S2 of y and N_e)')
    if cfg['b32_crossing_rule'] not in ('first', 'last'):
        raise ValueError('b32_crossing_rule is first or last')
    if cfg['inner_edge_rule']['rule'] not in ('B24_empty_fraction', 'production_strict_S400'):
        raise ValueError('Unknown inner_edge_rule')
    if cfg['mass_binning']['criterion_mask'] not in ('F2_strict_S400', 'B24'):
        raise ValueError('Unknown merged-bin criterion mask')
    if not cfg['scratch_batch_GiB'] > 0:
        raise ValueError('scratch_batch_GiB must be positive')
    return cfg


def paths(cfg, snap):
    run = cfg['run']
    return (f'{run}/snapshots/flamingo_{snap:04d}/flamingo_{snap:04d}.hdf5',
            f'{run}/SOAP-HBT/halo_properties_{snap:04d}.hdf5',
            Path(cfg['data_root'])/run/f'SOAP-HBT/membership_{snap:04d}')


def output(cfg, snap):
    return Path(cfg['output_root'])/f'{snap:04d}'


def snapshot(cfg, snap):
    # 64 MiB per-dataset chunk cache (was 16 MiB): FLAMINGO L1 chunks of Coordinates and XrayLuminosities are
    # 1048576 x 3 float64 = 24 MiB, so a 16 MiB cache decompressed them again for every cell. Values are unchanged.
    return X.XraySnapshot(F.Store(cfg['data_root']), paths(cfg, snap)[0], snap,
                          read_from='chunks', chunk_cache_bytes=64*2**20,
                          softening_fallback=(.0223, .0057), max_open_chunks=1,
                          xray_band=cfg['xray']['band_column'])


def _attrs(group):
    out = {}
    for k, v in dict(group.attrs).items():
        v = np.asarray(v)
        if v.dtype.kind in 'SO':
            v = [x.decode() if isinstance(x, bytes) else str(x) for x in v.reshape(-1)]
            out[k] = v[0] if len(v) == 1 else v
        else:
            out[k] = v.reshape(-1).tolist() if v.size > 1 else v.reshape(-1)[0].item()
    return out


def provenance(cfg, snap):
    """Inputs and environment that change values without changing config/code (T12a finding).

    SOAP Code/git_hash and header date, the full RecentlyHeatedGasFilter (AGN
    heating window), membership source (resolved directory, per-file sizes and
    mtimes), particle source, X-ray band metadata and library versions."""
    import platform
    import scipy
    top, soap_rel, member_dir = paths(cfg, snap)
    root = Path(cfg['data_root'])
    with h5py.File(root/soap_rel, 'r') as f:
        soap = dict(path=str(root/soap_rel), resolved=str((root/soap_rel).resolve()),
                    code=_attrs(f['Code']) if 'Code' in f else None,
                    header={k: v for k, v in _attrs(f['Header']).items()
                            if k in ('RunName', 'SnapshotDate', 'System', 'Redshift', 'Scale-factor', 'NumSubhalos_Total')},
                    heating_window=_attrs(f['Parameters/RecentlyHeatedGasFilter']))
    files = sorted(Path(member_dir).glob(f'membership_{snap:04d}.*.hdf5'),
                   key=lambda q: int(q.name.split('.')[-2]))
    membership = dict(directory=str(member_dir), resolved=str(Path(member_dir).resolve()), dataset='PartType0/GroupNr_bound',
                      host_map='SOAP InputHalos/HaloCatalogueIndex -> SOAP/HostHaloIndex (centrals: own row)',
                      n_files=len(files), files=[[q.name, q.stat().st_size, int(q.stat().st_mtime)] for q in files])
    s = snapshot(cfg, snap)
    with h5py.File(root/top, 'r') as f:
        swift = {k: v for k, v in (_attrs(f['Code']).items() if 'Code' in f else [])
                 if k in ('Git Revision', 'Git Branch', 'Git Date', 'Code Version', 'Compiler Name')}
    particles = dict(top=str(root/top), resolved=str((root/top).resolve()), source=s.source,
                     chunk_template=s.chunk_template, n_chunks=int(s.n_chunks), swift_code=swift)
    xray = dict(s.xray_meta, band_keV=cfg['xray']['band_keV'], band_note=cfg['xray']['band_note'])
    s.close()
    libraries = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                     h5py=h5py.__version__, hdf5=h5py.version.hdf5_version, psutil=psutil.__version__)
    return dict(soap=soap, membership=membership, particles=particles, xray=xray, libraries=libraries)


def identity(cfg, snap):
    """Freeze extraction settings/code; allow later fitting choices to change.

    Changing a loss, mass bin, fit range or B32 decision does not require a
    particle reread. Changing the stored grid or ownership population does.
    """
    keys = ['schema_version', 'data_root', 'run', 'log_mass_min', 'paint_mass_min_Msun',
            'seed', 'storage_edges', 'hsml_edges', 'agn_selection', 'xray', 'noise_sums']
    cache_key = (json.dumps({k: cfg[k] for k in keys}, sort_keys=True), snap)
    if cache_key in _IDENTITY_CACHE:
        return _IDENTITY_CACHE[cache_key]
    code = {n: sha(HERE/n) for n in ['pipeline.py', 'physics.py', 'xray_io.py']}
    code.update({f'legacy/{n}': sha(LEGACY/n) for n in ['common.py', 'flamingo_io.py', 'catalogue_stage.py']})
    payload = dict(extraction_config={k: cfg[k] for k in keys}, snapshot=snap, code=code,
                   provenance=provenance(cfg, snap))
    result = hashlib.sha256(json.dumps(payload, sort_keys=True, default=C.json_default).encode()).hexdigest(), payload
    _IDENTITY_CACHE[cache_key] = result
    return result


def central_selection(cfg):
    """Measured population: SOAP-HBT centrals with M200c >= 10^log_mass_min (schema 3: 10^11.7) and R200c > 0."""
    floor = 10**cfg['log_mass_min']
    return lambda d: (d['is_central'] == 1) & (d['m200c_msun'] >= floor) & (d['r_200_crit_mpc'] > 0)


def painted_mask(cfg, m200c):
    """A2-ii competitor census (unchanged in schema 3): measured centrals with M200c >= paint_mass_min_Msun."""
    return np.asarray(m200c) >= cfg['paint_mass_min_Msun']


def preflight(cfg, snap):
    """Headers, dataset shapes and a SOAP catalogue scan; no particle payloads."""
    guard()
    root = output(cfg, snap); root.mkdir(parents=True, exist_ok=True)
    top, soap_rel, member_dir = paths(cfg, snap)
    if not (Path(cfg['data_root'])/top).is_file():
        report = dict(snapshot=snap, redshift=cfg.get('pilot_redshifts', {}).get(str(snap)),
                      status='MISSING_PARTICLE_INPUT', expected_top=str(Path(cfg['data_root'])/top),
                      soap_present=(Path(cfg['data_root'])/soap_rel).is_file(),
                      membership_directory_present=member_dir.is_dir(), identity=identity(cfg, snap)[0],
                      missing_membership=[], admitted=False,
                      note='A SOAP catalogue cannot replace full gas or measure B32. No transfer is started.')
        write_json(root/'preflight.json', report)
        raise FileNotFoundError(report['expected_top'])
    s = snapshot(cfg, snap); soap = F.Soap(F.Store(cfg['data_root']), soap_rel)
    rows = soap.scan(F.SELECTION_COLUMNS, central_selection(cfg))
    # Membership order is checked again against each snapshot chunk at read.
    member_paths = [member_dir/f'membership_{snap:04d}.{i}.hdf5' for i in range(s.n_chunks)]
    missing = [str(p) for p in member_paths if not p.is_file()]
    n, nb = len(rows), len(cfg['storage_edges'])-1
    sums_bytes = n*2*3*len(AXES['phase'])*(6+len(XRAY_QUANTITIES)+len(NOISE_QUANTITIES))*nb*8
    # Merge histograms in uint64 so overlapping file contributions cannot
    # overflow. File checkpoints use uint32 after a checked conversion.
    hist_bytes = n*2*nb*(len(cfg['hsml_edges'])-1)*8
    report = dict(snapshot=snap, redshift=s.redshift, scale_factor=s.a, n_centrals=n,
                  status='INPUTS_PRESENT', admitted=not missing,
                  n_files=s.n_chunks, n_gas=s.n_gas_total, missing_membership=missing,
                  physical_softening_Mpc=min(s.softening_comoving_mpc*s.a, s.softening_max_physical_mpc),
                  uncompressed_sums_GiB=sums_bytes/2**30, uncompressed_histograms_GiB=hist_bytes/2**30,
                  stored_bytes_per_particle=s.field_bytes(),
                  storage_note='Histograms are SAVED compressed, not merely read. Estimate is uint64 before compression. Sums include the three X-ray-weighted quantities and the two noise sums (S2 of y and N_e). No download is performed',
                  fields={k: dict(shape=list(s.dataset(k).shape), factor=s.factor(k)) for k in F.GAS_FIELDS},
                  physics_axes=AXES, identity=identity(cfg, snap)[0])
    write_json(root/'preflight.json', report)
    soap.close(); s.close()
    if missing:
        raise RuntimeError('Missing HBT membership: cannot measure B32; no all-gas fallback')
    return report


def catalogue(cfg, snap, gate_ids=None):
    """Every central is measured; painted neighbours always use the FULL census.

    A restricted gate catalogue is allowed for testing, but its neighbour and
    own-satellite membership lists still come from the complete SOAP catalogue.
    HostHaloIndex is a SOAP ROW, whereas particle GroupNr_bound is an HBT ID.
    Mixing these two index spaces is a serious, silent ownership error.
    """
    guard()
    root = output(cfg, snap); root.mkdir(parents=True, exist_ok=True)
    token, payload = identity(cfg, snap)
    if (root/'catalogue.json').exists():
        old = json.loads((root/'catalogue.json').read_text())
        if old['identity'] != token or old['gate_ids'] != gate_ids:
            raise ValueError('Output belongs to different code/config/gate; choose a fresh output_root')
        return
    s = snapshot(cfg, snap)
    soap = F.Soap(F.Store(cfg['data_root']), paths(cfg, snap)[1])
    chosen = soap.scan(F.SELECTION_COLUMNS, central_selection(cfg))
    columns = {
        'halo_index': ('InputHalos/HaloCatalogueIndex', None),
        'centre_mpc': ('InputHalos/HaloCentre', C.MPC_CM),
        'm200c': ('SO/200_crit/TotalMass', C.MSUN_G),
        'r200c': ('SO/200_crit/SORadius', C.MPC_CM),
        'r200m': ('SO/200_mean/SORadius', C.MPC_CM),
        'm500c': ('SO/500_crit/TotalMass', C.MSUN_G),
        'r500c': ('SO/500_crit/SORadius', C.MPC_CM),
        'Y200_noagn': ('SO/200_crit/ComptonYWithoutRecentAGNHeating', C.MPC_CM**2),
        'Y200_all': ('SO/200_crit/ComptonY', C.MPC_CM**2),
        'Ngas200': ('SO/200_crit/NumberOfGasParticles', None),
    }
    cat = soap.read_columns(chosen, columns, optional=())
    cat['soap_row'] = chosen
    painted = painted_mask(cfg, cat['m200c'])
    neighbours = {k: cat[k][painted] for k in ['halo_index', 'centre_mpc', 'r200c', 'soap_row']}
    if gate_ids is not None:
        take = np.isin(cat['halo_index'], gate_ids)
        if take.sum() != len(gate_ids):
            raise ValueError('Gate IDs missing or duplicated in the central catalogue')
        cat = {k: v[take] for k, v in cat.items()}
    cat['centre_cmpc'] = cat['centre_mpc']/s.a
    cat['weight'] = np.ones(len(cat['m200c']))  # complete census, no signal/mass weighting
    # Eight spatial folds from a deterministic 4^3 cell partition; retain the
    # block itself so alternative spatial resampling is possible after the pass.
    ijk = np.floor(cat['centre_cmpc']/s.box_size_cmpc*4).astype(int) % 4
    cat['block'] = (ijk[:, 0]*4+ijk[:, 1])*4+ijk[:, 2]
    cat['fold'] = np.random.default_rng(cfg['seed']).permutation(64)[cat['block']] % 8
    cat['eps_over_r200c'] = min(s.softening_comoving_mpc*s.a, s.softening_max_physical_mpc)/cat['r200c']
    fb = s.cosmology['baryon_fraction']  # total matter includes massive neutrinos
    cat['p200'], cat['ne_scale'] = P.scales(cat['m200c'], cat['r200c'], fb)
    # Build an HBT-ID -> host SOAP-row map once. Satellites of the central
    # count as own-host bound; unbound particles are a separate class.
    all_ids = soap.read('InputHalos/HaloCatalogueIndex')
    all_central = soap.read('InputHalos/IsCentral').astype(bool)
    host_row = soap.read('SOAP/HostHaloIndex').astype(np.int64)
    host_row[all_central] = np.flatnonzero(all_central)
    order = np.argsort(all_ids)
    if np.any(np.diff(all_ids[order]) <= 0):
        raise ValueError('HBT IDs are not unique')
    np.savez_compressed(root/'membership_map.npz', id=all_ids[order], host_row=host_row[order])
    reach = cfg['storage_edges'][-1]*cat['r200c']/s.a
    h, cell = sphere_cells(cat['centre_cmpc'], reach, s.cell_size_cmpc, s.dimension,
                           s.lookup, s.box_size_cmpc, .1*s.cell_size_cmpc)
    cells, ptr, halo = csr_map(h, cell)
    cat.update(csr_cells=cells, csr_ptr=ptr, csr_halo=halo)
    np.savez_compressed(root/'catalogue.npz', **cat)
    np.savez_compressed(root/'painted_neighbours.npz', **neighbours)
    write_json(root/'catalogue.json', dict(identity=token, frozen=payload, snapshot=snap,
               redshift=s.redshift, scale_factor=s.a, box_cmpc=s.box_size_cmpc,
               baryon_fraction=fb, heating=soap.heating_filter(), gate_ids=gate_ids,
               n_haloes=len(cat['m200c']), n_files=s.n_chunks, axes=AXES, xray_axes=XRAY_AXES, noise_axes=NOISE_AXES,
               n_painted_competitors=int(painted.sum()), log_mass_min=cfg['log_mass_min'],
               n_haloes_below_12p5=int(np.sum(cat['m200c'] < 10**12.5)),
               catalogue_sha256=sha(root/'catalogue.npz'), membership_sha256=sha(root/'membership_map.npz')))
    soap.close(); s.close()


def accumulate(data, member_host, host_row, keep, x, edges, hs_edges, scale, noise=False):
    """Pure accumulation core, shared by real extraction and independent tests.

    keep is the A2-ii geometric ownership mask. Binding and geometry are
    independent axes: own-bound gas can lie in a neighbour's geometric region.
    noise=True (schema 5, the extraction) also returns the noise sums, shape (2 a2ii, 3 binding, 1 phase, 2, nb):
    S2_y = sum_p y_p^2 and S2_e = sum_p N_e,p^2 over the same retained particles, with the same cell code, as the
    sums of y_p (quantity 3) and N_e,p (quantity 4). They are two further bincounts; the six sums and the histograms
    are computed by the unchanged statements, so they are bitwise the schema-4 values.
    """
    # The user chose the literature not_recent_AGN measurement only. Remove
    # heated particles from both sums and resolution histograms. Retaining a
    # singleton phase axis keeps the remaining selections easy to inspect.
    retained = ~np.asarray(data['recently_heated'], bool)
    data = {k: np.asarray(v)[retained] for k, v in data.items()}
    member_host, keep, x = member_host[retained], keep[retained], x[retained]
    shell = np.minimum(np.searchsorted(edges, x, side='right')-1, len(edges)-2)
    if np.any(shell < 0) or np.any(x > edges[-1]):
        raise ValueError('Caller must clip to the full extraction sphere')
    binding = np.where(member_host == host_row, 0, np.where(member_host < 0, 2, 1))
    code = ((~keep).astype(int)*3+binding)*(len(edges)-1)+shell
    volume = data['Masses']/data['Densities']
    electrons = data['ElectronNumberDensities']*volume
    quantities = [np.ones(len(x)), data['Masses'], volume, data['ComptonYParameters'],
                  electrons, electrons*Boltzmann*data['Temperatures']]
    sums = np.stack([np.bincount(code, weights=q, minlength=2*3*(len(edges)-1))
                     .reshape(2, 3, 1, len(edges)-1) for q in quantities], axis=-2)
    # Preserve both all-gas and selected (A2-ii, AGN-removed) h distributions.
    hs = data['SmoothingLengths']*scale
    bins = np.searchsorted(hs_edges, hs, side='right')-1
    if np.any((bins < 0) | (bins >= len(hs_edges)-1)):
        raise ValueError('Smoothing-length histogram overflow: extend config, do not clip silently')
    hcode = shell*(len(hs_edges)-1)+bins
    hist = np.stack([np.bincount(hcode[sel], minlength=(len(edges)-1)*(len(hs_edges)-1))
                     .reshape(len(edges)-1, len(hs_edges)-1)
                     for sel in [np.ones(len(x), bool), keep]])
    if not noise:
        return sums, hist
    y = np.asarray(data['ComptonYParameters'], dtype=np.float64)
    noise_sums = np.stack([np.bincount(code, weights=q*q, minlength=2*3*(len(edges)-1))
                           .reshape(2, 3, 1, len(edges)-1) for q in (y, electrons)], axis=-2)
    return sums, hist, noise_sums


def accumulate_xray(data, member_host, host_row, keep, x, edges, xray):
    """X-ray-weighted linear sums of one halo's particles: shape (2 a2ii, 3 binding, 1 phase, 3, nb).

    data holds the production fields plus 'lx' [erg/s, chosen band] and 'sfr' (raw sign). The selection repeats
    accumulate(): recently AGN-heated gas removed, then the hot X-ray phase SFR <= 0 and T >= 1e5 K (B24) kept.
    Quantities, summed over the selected particles i of each (side, binding, shell) cell, with L_i the band
    luminosity [erg/s], n_e,i the electron number density [physical Mpc^-3] and T_i the temperature [K]:
      sum L_i [erg/s], sum L_i n_e,i [erg/s Mpc^-3], sum L_i n_e,i T_i [erg/s Mpc^-3 K], the last computed as
      (L_i n_e,i) T_i.
    X-ray-weighted electron density n_X = sum L n_e / sum L [physical Mpc^-3] and the exact X-ray-weighted electron
    pressure P_X = k_B sum L n_e T / sum L [J physical Mpc^-3] (k_B = 1.380649e-23 J/K). Schema 5 (user 2026-11-25:
    "I need the density and pressure, as that is the focus. Temperature is not needed in this case, nor luminosity
    alone") drops sum L_i T_i (schema-4 column 2), so T_X = sum L T / sum L is no longer available. Each bincount is
    independent of the others, so the three kept sums are bitwise the schema-4 columns 0, 1 and 3.
    """
    retained = ~np.asarray(data['recently_heated'], bool)
    hot = retained & X.hot_phase(data['sfr'], data['Temperatures'], xray['hot_phase']['sfr_max'],
                                 xray['hot_phase']['temperature_min_K'])
    nb = len(edges)-1
    x = np.asarray(x)[hot]
    shell = np.minimum(np.searchsorted(edges, x, side='right')-1, nb-1)
    if np.any(shell < 0) or np.any(x > edges[-1]):
        raise ValueError('Caller must clip to the full extraction sphere')
    member_host, keep = np.asarray(member_host)[hot], np.asarray(keep)[hot]
    binding = np.where(member_host == host_row, 0, np.where(member_host < 0, 2, 1))
    code = ((~keep).astype(int)*3+binding)*nb+shell
    lx = np.asarray(data['lx'])[hot]
    lx_ne = lx*np.asarray(data['ElectronNumberDensities'])[hot]
    quantities = [lx, lx_ne, lx_ne*np.asarray(data['Temperatures'])[hot]]
    return np.stack([np.bincount(code, weights=q, minlength=2*3*nb).reshape(2, 3, 1, nb) for q in quantities], axis=-2)


def _plan_passes(order, cell_rows, rows, capacity):
    """Split `rows` into passes whose peak number of simultaneously open haloes fits `capacity` slots.

    order: the file's cells in read order; a halo is open from its first to its last cell in that order.
    Returns [(rows_of_pass (set), last_cell_position {row: pos}, peak_open)]."""
    def stats(subset):
        first, last = {}, {}
        for pos, c in enumerate(order):
            for h in cell_rows[int(c)]:
                h = int(h)
                if h in subset:
                    first.setdefault(h, pos)
                    last[h] = pos
        events = np.zeros(len(order)+1, int)
        for h in first:
            events[first[h]] += 1
            events[last[h]+1] -= 1
        return last, int(np.cumsum(events).max()) if len(first) else 0
    passes, pending = [], [np.asarray(rows)]
    while pending:
        part = pending.pop(0)
        subset = set(int(h) for h in part)
        last, peak = stats(subset)
        if peak <= capacity or len(part) <= 1:
            passes.append((subset, last, peak))
        else:
            half = len(part)//2
            pending[:0] = [part[:half], part[half:]]
    return passes


def extract_file(task):
    cfg, snap, file_id = task
    cpu_started = time.process_time()
    guard()
    root = output(cfg, snap)
    meta = json.loads((root/'catalogue.json').read_text())
    if meta['identity'] != identity(cfg, snap)[0]:
        raise ValueError('Catalogue code/config changed; use a fresh output root')
    target = root/'files'/f'file_{file_id:03d}.hdf5'
    receipt = target.with_suffix('.json')
    if target.exists() and receipt.exists():
        old = json.loads(receipt.read_text())
        if old['identity'] != meta['identity'] or old['sha256'] != sha(target):
            raise ValueError('Checkpoint identity/hash mismatch')
        return old
    target.parent.mkdir(exist_ok=True)
    cat = dict(np.load(root/'catalogue.npz'))
    pop = dict(np.load(root/'painted_neighbours.npz'))
    mmap = dict(np.load(root/'membership_map.npz'))
    s = snapshot(cfg, snap)
    xray = cfg['xray']
    cells = cat['csr_cells'][s.cell_file[cat['csr_cells']] == file_id]
    selected_rows = np.unique(np.concatenate([cat['csr_halo'][cat['csr_ptr'][j]:cat['csr_ptr'][j+1]]
                              for j in np.searchsorted(cat['csr_cells'], cells)])) if len(cells) else np.array([], int)
    halo_cpu = np.zeros(len(selected_rows))
    write_cpu = np.zeros(len(selected_rows))
    cell_cpu, particles_read, cells_read = 0., 0, 0
    edges, hs_edges = np.array(cfg['storage_edges']), np.array(cfg['hsml_edges'])
    nb, nh, nx, nn = len(edges)-1, len(hs_edges)-1, len(XRAY_QUANTITIES), len(NOISE_QUANTITIES)
    shape = (len(selected_rows), 2, 3, len(AXES['phase']), 6, nb)
    xshape = (len(selected_rows), 2, 3, len(AXES['phase']), nx, nb)
    nshape = (len(selected_rows), 2, 3, len(AXES['phase']), nn, nb)
    hist_shape = (len(selected_rows), 2, nb, nh)
    scratch_base = Path(cfg['scratch_root'])
    if not str(scratch_base).startswith(SCRATCH_PREFIXES):
        raise ValueError('Large work arrays require node-local scratch_root')
    scratch_base.mkdir(parents=True, exist_ok=True)
    per_row = (2*3*len(AXES['phase'])*(6+nx+nn)*nb+2*nb*nh)*8
    capacity = max(1, int(cfg['scratch_batch_GiB']*2**30//per_row))
    cell_rows = {int(c): cat['csr_halo'][cat['csr_ptr'][j]:cat['csr_ptr'][j+1]]
                 for c, j in zip(cells, np.searchsorted(cat['csr_cells'], cells))}
    passes = _plan_passes(s.read_order(cells), cell_rows, selected_rows, capacity)
    slots_needed = max([pk for _, _, pk in passes] + [0])
    if shutil.disk_usage(scratch_base).free < slots_needed*per_row*1.1+5*2**30:
        raise RuntimeError('Insufficient node-local scratch for the open haloes of this file task')
    # A per-file spatial tree supplies all painted competitors that could
    # beat the current halo. The exact scaled-distance comparison follows.
    tree = cKDTree(pop['centre_mpc']/s.a % s.box_size_cmpc, boxsize=s.box_size_cmpc)
    neighbour_cache = {}
    started = time.time()
    peak_scratch = 0
    member_path = paths(cfg, snap)[2]/f'membership_{snap:04d}.{file_id}.hdf5'
    temporary = target.with_suffix('.tmp')
    with h5py.File(temporary, 'w') as out, h5py.File(member_path, 'r') as member_file:
        out.attrs['identity'] = meta['identity']
        out.attrs['xray_band'] = json.dumps(dict(s.xray_meta, band_keV=xray['band_keV']), default=C.json_default)
        out.attrs['xray_quantities'] = json.dumps(XRAY_QUANTITIES)
        out.attrs['noise_quantities'] = json.dumps(NOISE_QUANTITIES)
        out.attrs['passes'] = len(passes)
        out.create_dataset('rows', data=selected_rows)
        d_sums = out.create_dataset('sums', shape=shape, dtype='float64', compression='gzip', shuffle=True,
                                    chunks=(1,)+shape[1:] if len(selected_rows) else None)
        d_hist = out.create_dataset('hsml_hist', shape=hist_shape, dtype='uint32', compression='gzip', shuffle=True,
                                    chunks=(1,)+hist_shape[1:] if len(selected_rows) else None)
        d_xray = out.create_dataset('xray_sums', shape=xshape, dtype='float64', compression='gzip', shuffle=True,
                                    chunks=(1,)+xshape[1:] if len(selected_rows) else None)
        d_noise = out.create_dataset('noise_sums', shape=nshape, dtype='float64', compression='gzip', shuffle=True,
                                     chunks=(1,)+nshape[1:] if len(selected_rows) else None)
        members = member_file['PartType0/GroupNr_bound']
        if len(members) != len(s._chunk(file_id)['PartType0/Masses']):
            raise ValueError('Membership and gas chunk particle counts differ')
        position = {int(h): i for i, h in enumerate(selected_rows)}
        written = np.zeros(len(selected_rows), bool)
        for subset, last_pos, peak in passes:
            pass_cells = s.read_order(np.array([c for c in cells if any(int(h) in subset for h in cell_rows[int(c)])], np.int64))
            # H3 review fix (2026-11-18): release positions must index pass_cells, not the full file order used by
            # _plan_passes; otherwise any multi-pass file never releases its slots (crash). Single pass: unchanged.
            last_pos = {int(h): p for p, c in enumerate(pass_cells) for h in cell_rows[int(c)] if int(h) in subset}
            n_slots = max(peak, 1)
            with tempfile.TemporaryDirectory(prefix=f'flamingo_{snap}_{file_id}_', dir=scratch_base) as work:
                sums = np.lib.format.open_memmap(Path(work)/'sums.npy', mode='w+', dtype='float64', shape=(n_slots,)+shape[1:])
                xsum = np.lib.format.open_memmap(Path(work)/'xray.npy', mode='w+', dtype='float64', shape=(n_slots,)+xshape[1:])
                nsum = np.lib.format.open_memmap(Path(work)/'noise.npy', mode='w+', dtype='float64', shape=(n_slots,)+nshape[1:])
                hist = np.lib.format.open_memmap(Path(work)/'hist.npy', mode='w+', dtype='uint64', shape=(n_slots,)+hist_shape[1:])
                free, slot = list(range(n_slots))[::-1], {}
                for i, cell in enumerate(pass_cells):
                    guard()
                    cell_started = time.process_time()
                    data = s.read_cell(cell, heating=meta['heating'])
                    data['lx'], data['sfr'] = s.read_xray(cell)
                    start, count = int(s.cell_offset[cell]), int(s.counts[cell])
                    member = np.asarray(members[start:start+count], dtype=np.int64)
                    member_host = np.full(count, -1, np.int64)
                    bound = member >= 0
                    index = np.searchsorted(mmap['id'], member[bound])
                    if np.any(index >= len(mmap['id'])) or not np.array_equal(mmap['id'][index], member[bound]):
                        raise ValueError('Bound HBT particle ID absent from SOAP; cannot infer host')
                    member_host[bound] = mmap['host_row'][index]
                    haloes = [int(h) for h in cell_rows[int(cell)] if int(h) in subset]
                    for h in haloes:                  # a fresh, zeroed slot at the halo's first cell
                        if h not in slot:
                            k = slot[h] = free.pop()
                            sums[k] = 0.
                            xsum[k] = 0.
                            nsum[k] = 0.
                            hist[k] = 0
                    # Query particles once per cell, rather than testing all
                    # particles against every halo. Use unwrapped periodic images.
                    centre = s.cell_centres_cmpc[cell]
                    pos = data['Coordinates']
                    unwrapped = pos-s.box_size_cmpc*np.rint((pos-centre)/s.box_size_cmpc)
                    particles = cKDTree(unwrapped, balanced_tree=False, compact_nodes=False)
                    cell_cpu += time.process_time()-cell_started
                    particles_read += len(pos)
                    cells_read += 1
                    for h in haloes:
                        halo_started = time.process_time()
                        r = cat['r200c'][h]; reach = edges[-1]*r/s.a
                        image = cat['centre_cmpc'][h]+s.box_size_cmpc*np.rint((centre-cat['centre_cmpc'][h])/s.box_size_cmpc)
                        take = np.asarray(particles.query_ball_point(image, reach), dtype=int)
                        if len(take):
                            delta = pos[take]-cat['centre_cmpc'][h]
                            delta -= s.box_size_cmpc*np.rint(delta/s.box_size_cmpc)
                            x = np.linalg.norm(delta, axis=1)*s.a/r
                            inside = x <= edges[-1]
                            take, x = take[inside], x[inside]
                            if h not in neighbour_cache:
                                maximum = edges[-1]*(r+pop['r200c'].max())/s.a
                                nbr = np.asarray(tree.query_ball_point(cat['centre_cmpc'][h] % s.box_size_cmpc, maximum), int)
                                distance = pop['centre_mpc'][nbr]-cat['centre_mpc'][h]
                                distance -= s.box_size_cmpc*s.a*np.rint(distance/(s.box_size_cmpc*s.a))
                                match = (pop['halo_index'][nbr] != cat['halo_index'][h]) & (np.linalg.norm(distance, axis=1) < edges[-1]*(r+pop['r200c'][nbr]))
                                neighbour_cache[h] = nbr[match]
                            keep = np.ones(len(x), bool)
                            for neighbour in neighbour_cache[h]:
                                d = pos[take]*s.a-pop['centre_mpc'][neighbour]
                                d -= s.box_size_cmpc*s.a*np.rint(d/(s.box_size_cmpc*s.a))
                                keep &= np.linalg.norm(d, axis=1)/pop['r200c'][neighbour] >= x
                            one = {k: v[take] for k, v in data.items()}
                            block, hh, nblock = accumulate(one, member_host[take], cat['soap_row'][h], keep, x, edges,
                                                           hs_edges, s.a/r, noise=True)
                            xblock = accumulate_xray(one, member_host[take], cat['soap_row'][h], keep, x, edges, xray)
                            k = slot[h]
                            sums[k] += block
                            xsum[k] += xblock
                            nsum[k] += nblock
                            hist[k] += hh.astype('uint64')
                        halo_cpu[position[h]] += time.process_time()-halo_started
                    peak_scratch = max(peak_scratch, sum(f.stat().st_blocks*512 for f in Path(work).iterdir()))
                    for h in haloes:                  # release haloes whose last cell in this file was this one
                        if last_pos[h] != i:
                            continue
                        write_started = time.process_time()
                        k = slot.pop(h)
                        if hist[k].max() > np.iinfo('uint32').max:
                            raise OverflowError('Per-shell histogram does not fit uint32')
                        d_sums[position[h]] = sums[k]
                        d_xray[position[h]] = xsum[k]
                        d_noise[position[h]] = nsum[k]
                        d_hist[position[h]] = hist[k].astype('uint32')
                        written[position[h]] = True
                        free.append(k)
                        write_cpu[position[h]] = time.process_time()-write_started
                    # Bound HDF5 decompression caches by periodically closing them.
                    if (i+1) % 8 == 0:
                        s.close(); s = snapshot(cfg, snap)
                if slot:
                    raise RuntimeError('Haloes left open after their last cell: slot bookkeeping error')
                del sums, xsum, nsum, hist
        if not written.all():
            raise RuntimeError('Some halo rows of this file were never written')
        out.create_dataset('halo_cpu_seconds', data=halo_cpu)
        out.create_dataset('write_cpu_seconds', data=write_cpu)
    temporary.replace(target)
    s.close()
    result = dict(identity=meta['identity'], file=file_id, cells=len(cells), cells_read=cells_read,
                  passes=len(passes), slots=slots_needed, slot_capacity=capacity,
                  n_halo_parts=len(selected_rows), seconds=time.time()-started,
                  process_cpu_seconds=time.process_time()-cpu_started,
                  cell_preparation_cpu_seconds=cell_cpu, halo_cpu_seconds=float(halo_cpu.sum()),
                  writing_cpu_seconds=float(write_cpu.sum()), peak_scratch_bytes=int(peak_scratch),
                  scratch_bytes_per_halo_part=per_row,
                  particles_read=particles_read, compressed_bytes=target.stat().st_size, sha256=sha(target))
    write_json(receipt, result)
    return result


def merge(cfg, snap):
    """Merge file products without holding the whole snapshot product in RAM."""
    guard()
    root = output(cfg, snap)
    meta = json.loads((root/'catalogue.json').read_text())
    n, nb, nh = meta['n_haloes'], len(cfg['storage_edges'])-1, len(cfg['hsml_edges'])-1
    target = root/'shell_sums.hdf5'
    if target.exists():
        raise ValueError('Merged product exists; preserve it and use analyse for post-processing')
    sources = {}
    for i in range(meta['n_files']):
        path = root/'files'/f'file_{i:03d}.hdf5'
        receipt = json.loads(path.with_suffix('.json').read_text())
        if receipt['identity'] != identity(cfg, snap)[0] or receipt['sha256'] != sha(path):
            raise ValueError(f'Incomplete or stale file task {i}')
        sources[path.name] = receipt['sha256']
    with h5py.File(target.with_suffix('.tmp'), 'w') as out:
        out.attrs['identity'] = meta['identity']
        out.create_dataset('edges', data=cfg['storage_edges'])
        out.create_dataset('hsml_edges', data=cfg['hsml_edges'])
        sums = out.create_dataset('sums', shape=(n, 2, 3, len(AXES['phase']), 6, nb), dtype='float64',
                                  chunks=(1, 2, 3, len(AXES['phase']), 6, nb), compression='gzip', shuffle=True)
        hist = out.create_dataset('hsml_hist', shape=(n, 2, nb, nh), dtype='uint64',
                                  chunks=(1, 2, nb, nh), compression='gzip', shuffle=True)
        nx = len(XRAY_QUANTITIES)
        xsums = out.create_dataset('xray_sums', shape=(n, 2, 3, len(AXES['phase']), nx, nb), dtype='float64',
                                   chunks=(1, 2, 3, len(AXES['phase']), nx, nb), compression='gzip', shuffle=True)
        out.attrs['xray_quantities'] = json.dumps(XRAY_QUANTITIES)
        out.attrs['xray_axes'] = json.dumps(XRAY_AXES)
        out.attrs['xray_units'] = ('L_X erg/s (physical CGS factor of the chosen band); n_e physical Mpc^-3; T K; '
                                    'n_X = sum(L_X n_e) / sum(L_X) in physical Mpc^-3; '
                                    'P_X = k_B sum(L_X n_e T) / sum(L_X) in J per physical Mpc^3 with k_B = 1.380649e-23 J/K')
        nn = len(NOISE_QUANTITIES)
        nsums = out.create_dataset('noise_sums', shape=(n, 2, 3, len(AXES['phase']), nn, nb), dtype='float64',
                                   chunks=(1, 2, 3, len(AXES['phase']), nn, nb), compression='gzip', shuffle=True)
        out.attrs['noise_quantities'] = json.dumps(NOISE_QUANTITIES)
        out.attrs['noise_axes'] = json.dumps(NOISE_AXES)
        out.attrs['noise_units'] = NOISE_UNITS
        for name in sources:
            guard()
            with h5py.File(root/'files'/name) as part:
                out.attrs['xray_band'] = part.attrs['xray_band']
                for k, h in enumerate(part['rows']):
                    sums[h] = sums[h]+part['sums'][k]
                    hist[h] = hist[h]+part['hsml_hist'][k]
                    xsums[h] = xsums[h]+part['xray_sums'][k]
                    nsums[h] = nsums[h]+part['noise_sums'][k]
    target.with_suffix('.tmp').replace(target)
    # Independent SOAP aperture check uses ALL gas, independently of A2-ii.
    cat = dict(np.load(root/'catalogue.npz'))
    end = np.searchsorted(cfg['storage_edges'], 1.)
    rel, count_delta = [], []
    with h5py.File(target) as f:
        for h in range(n):
            a = f['sums'][h]
            measured_y = a[:, :, 0, 3, :end].sum()
            measured_n = a[:, :, :, 0, :end].sum()
            if cat['Y200_noagn'][h] > 0:
                rel.append(measured_y/cat['Y200_noagn'][h]-1)
            count_delta.append(measured_n-cat['Ngas200'][h])
    qa = dict(identity=meta['identity'], sources=sources, merged_sha256=sha(target),
              median_abs_Y200_error=float(np.median(np.abs(rel))) if rel else None,
              p99_abs_Y200_error=float(np.quantile(np.abs(rel), .99)) if rel else None,
              max_abs_count_delta=float(np.max(np.abs(count_delta))))
    qa['count_difference_scope'] = 'Retained not_recent_AGN gas versus SOAP all-phase gas count; removed heated particles contribute to this diagnostic difference. Y200 uses the matching AGN-removed SOAP field.'
    qa['passed'] = bool(rel and qa['median_abs_Y200_error'] < .001 and qa['p99_abs_Y200_error'] < .05)
    write_json(root/'extraction_verification.json', qa)
    if not qa['passed']:
        raise RuntimeError('SOAP aperture gate failed; measurements retained for diagnosis')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'config.json')
    parser.add_argument('--snap', type=int, required=True)
    parser.add_argument('--stage', choices=['preflight', 'catalogue', 'extract', 'merge', 'prepare', 'analyse'], required=True)
    parser.add_argument('--truncation-scheme', default='both',
                        choices=['both', 'all', 'per_mass_bin', 'global_fixed',
                                 'per_mass_bin_recomputed', 'global_recomputed'])
    parser.add_argument('--file', type=int)
    parser.add_argument('--gate-ids', type=int, nargs='+')
    args = parser.parse_args(); cfg = load_config(args.config)
    if args.stage == 'preflight':
        print(json.dumps(preflight(cfg, args.snap), indent=2))
    elif args.stage == 'catalogue':
        catalogue(cfg, args.snap, args.gate_ids)
    elif args.stage == 'extract':
        count = json.loads((output(cfg, args.snap)/'catalogue.json').read_text())['n_files']
        tasks = [(cfg, args.snap, i) for i in ([args.file] if args.file is not None else range(count))]
        with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
            for result in pool.map(extract_file, tasks):
                print(json.dumps(result), flush=True)
    elif args.stage == 'merge':
        merge(cfg, args.snap)
    elif args.stage == 'prepare':
        from prepare_inputs import prepare
        prepare(cfg, args.snap)
    else:
        from postprocess import analyse
        analyse(cfg, args.snap, args.truncation_scheme)


if __name__ == '__main__':
    main()
