"""Gas Compton-y and electron meshes per snapshot (schema-3 addition, BB J2_v2_gas_grid, 2026-11-19; recently
AGN-heated mesh dropped in schema 4, BB V1_v2_xray_grid_update, 2026-11-24; per-file sums of squared weights added in
BB V3_w2_wording, 2026-11-25).

Purpose: the halo x total-gas cross spectrum (BC step-3 2-halo amplitude A_2h^FT, and the projected-profile
estimator D2) can be computed later for every snapshot by post-processing, without another particle pass.
This module is separate from pipeline.py on purpose: pipeline.py (whose sha256 is part of the halo extraction
identity) is NOT changed, so every halo product (shell sums, X-ray sums, smoothing histograms, catalogue,
identity) is exactly what it was. The grid has its own identity, its own directory (grid_files/) and its own
merged file (gas_grid.hdf5).

Schema 4 (2026-11-24): only the not recently AGN-heated gas is deposited, i.e. the same gas as the shell sums.
User 2026-11-24: "Why do you want to include recently heated AGN gas? In the literature it is excluded.";
AGENTS.md: "Do not retain the second AGN phase". The recently heated particles are still read (the heating flag
needs their temperature and AGN scale factor) and counted, so that deposited + excluded = the header particle
number, but their weights are neither deposited nor summed. The selection axis stays (length 1) so that
readers index mesh[0] as before.

Symbols
-------
p            a gas particle of the snapshot (every PartType0 particle of every chunk file is read once).
r_p          comoving position [cMpc] (Coordinates), taken modulo the box side L [cMpc].
Y_p          ComptonYParameters [physical Mpc^2].
N_e,p        electron number n_e,p m_p / rho_p (ElectronNumberDensities [physical Mpc^-3] x Masses [Msun] /
             Densities [physical Msun Mpc^-3]).
sigma_T      Thomson cross-section 6.6524587321e-25 cm^2 (CODATA 2018), converted to physical Mpc^2.
w_p          the deposited weight: field 'y_Mpc2' w_p = Y_p; field 'sigmaT_Ne_Mpc2' w_p = sigma_T N_e,p
             (computed as (sigma_T n_e) m / rho, the BC step-1 operation order). Raw electron counts (~1e66) are
             not deposited: sigma_T N_e has the same projection as Y (tau = int dchi a^-2 rho_e).
selection    'not_recent_AGN' = gas that is NOT recently AGN-heated by SOAP's Parameters/RecentlyHeatedGasFilter
             (the gas the shell sums keep, and BC step-1 'kept' totals). It is the only selection (schema 4);
             the recently heated rest is excluded, as in the shell sums and the literature.
N, F, H_F    mesh points per side, fold factor, mesh spacing H_F = L / (F N).
s            interlacing index 0 or 1; mesh s has its node (i, j, k) at ((i, j, k) + s/2) H_F modulo L/F.

Deposit (cloud in cell, as BC step 1 bc_kernels.deposit_targets and lane B av_kernels.deposit_cic):
  u = (r_p mod L) F N / L - s/2 per axis; i0 = floor(u) mod N, i1 = (i0 + 1) mod N, t = u - floor(u);
  node (a, b, c) in {i0, i1}^3 receives w_p * (x-weight * y-weight) * z-weight with weight (1 - t) at i0 and t at i1.
  No division by the cell volume: each node holds a sum of w_p [physical Mpc^2]. floor(u) mod N equals
  floor(((r_p mod L) mod (L/F)) / H_F) (folding), so the folded mesh of fold F is the CIC mesh of r mod L/F.
Fourier convention (lane B av_power): D_s = DFT (numpy rfftn) of mesh s; at k = 2 pi F m / L (m integer)
  delta(k) = [D_0(k) + exp(-i (k_x + k_y + k_z) H_F / 2) D_1(k)] / 2 / W(k),  W(k) = prod_i sinc^2(k_i H_F / 2),
  and P_ab(k) = <Re delta_a delta_b^*> / V with V = L^3 (the FULL box volume) for every fold.

Sum of squared weights and the auto-spectrum shot noise (BB V3_w2_wording; user 2026-11-25 "Ok, add it"):
  S2_a = sum_p w_a,p^2 [physical Mpc^4] over the deposited (not recently AGN-heated) particles p, per field a
  (a = y_Mpc2: w = Y_p; a = sigmaT_Ne_Mpc2: w = sigma_T N_e,p). Stored per chunk file ('particle_sums_w2') and, in the
  merged file, per file and as their file-order sum ('particle_sums_w2_total'). For particles placed at random
  (Poisson), the estimator above has <P_aa(k)> = A_F(k) S2_a / L^3 at every k != 0, so the shot-noise term of a gas
  AUTO spectrum is N_a(k) = A_F(k) S2_a / L^3 [physical Mpc^4 per comoving Mpc^3, the units of P_aa], with the
  interlaced-CIC aliasing factor A_F(k) = sum over n in Z^3 with n_x + n_y + n_z even of W(k + 2 pi n / H_F)^2 / W(k)^2
  (interlacing cancels odd n; A_F -> 1 for k << pi / H_F). Folding keeps every particle, so S2_a is the same for every
  fold. The halo x gas cross spectrum has no such term (different point sets). The y x sigma_T N_e cross spectrum of the
  same gas has the term sum_p Y_p sigma_T N_e,p / L^3, which is NOT stored.

Products
--------
grid_files/gas_grid_NNN.hdf5 (+ .json receipt): per chunk file, 'mesh' float64 (selection 1, field 2, fold, 2, N, N, N),
  'particle_sums' (1, 2) = sum_p w_p over deposited particles, 'particle_sums_w2' (1, 2) = sum_p w_p^2 over the same
  particles (per buffered block a numpy sum of w^2, then math.fsum over the blocks, as 'particle_sums'),
  'particle_counts' (1,) deposited particles,
  'excluded_recent_AGN_count' () recently heated particles read and not deposited, 'mesh_sums' (1, 2, fold, 2).
gas_grid.hdf5: the same 'mesh' summed over files in file order 0, 1, ..., n-1 (deterministic float64 order),
  per-file 'particle_sums' (n, 1, 2), 'particle_sums_w2' (n, 1, 2), 'particle_counts' (n, 1) and
  'excluded_recent_AGN_counts' (n,), 'particle_sums_w2_total' (1, 2) = the per-file 'particle_sums_w2' added to a zero
  float64 array in file order 0, 1, ..., n-1 (S2_a = particle_sums_w2_total[0, a]), attributes identity /
  grid_convention / sources.
gas_grid_verification.json: sum conservation of every mesh against the particle sums,
  deposited + excluded particle count = header.

Usage (maas, through guarded_run.py at nice 19):
  python gas_grid.py --snap 77 --stage extract [--file N]      (all files with config workers, or one file)
  python gas_grid.py --snap 77 --stage merge
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
import math
from pathlib import Path
import resource
import time

import h5py
from numba import njit
import numpy as np

import pipeline as PL
import flamingo_io as F          # legacy reader, imported read-only through pipeline's sys.path entry
import common as C

HERE = Path(__file__).resolve().parent
SIGMA_T_CM2 = 6.6524587321e-25
SIGMA_T_MPC2 = SIGMA_T_CM2/C.MPC_CM**2
SELECTIONS = ['not_recent_AGN']   # schema 4: the recently AGN-heated mesh is dropped
FIELDS = ['y_Mpc2', 'sigmaT_Ne_Mpc2']
READ_FIELDS = ('Coordinates', 'ComptonYParameters', 'ElectronNumberDensities', 'Masses', 'Densities')
GRID_DIR = 'grid_files'
CORNERS = list(itertools.product((0, 1), repeat=3))   # (x, y, z) offsets: 000, 001, 010, ... 111 (BC order)


def preset(gcfg, box_cmpc):
    """Mesh size and fold factors for this box side (config gas_grid.presets, keyed by the box side in cMpc)."""
    if gcfg.get('selections') != SELECTIONS or gcfg.get('fields') != FIELDS:
        raise ValueError(f'gas_grid selections/fields must be {SELECTIONS} / {FIELDS} (the code axes)')
    for key, value in gcfg['presets'].items():
        if abs(float(key)/box_cmpc-1) < 1e-6:
            n, folds = int(value['mesh_n']), [int(f) for f in value['folds']]
            if n & (n-1) or n < 2:
                raise ValueError('mesh_n must be a power of two (BC step-1 index rule)')
            return n, folds
    raise ValueError(f'No gas_grid preset for box {box_cmpc} cMpc: add one and state its k range')


@njit(cache=False, nogil=True)
def _cic_kernel(pos, w, box, folds, out):
    """pos (m, 3) in [0, box); w (m, q); folds float64; out (q, n_fold, 2, n, n, n). Loop and operation order of
    BC step 1 bc_kernels.deposit_targets: for each fold, particle and interlacing, the 8 corner weights
    c = (x-weight * y-weight) * z-weight, then out += w * c in the corner order 000, 001, ..., 111."""
    m = pos.shape[0]
    nq = w.shape[1]
    n = out.shape[3]
    for f in range(folds.shape[0]):
        inv = folds[f] * n / box
        for p in range(m):
            for s in range(2):
                a0 = pos[p, 0] * inv - 0.5 * s
                a1 = pos[p, 1] * inv - 0.5 * s
                a2 = pos[p, 2] * inv - 0.5 * s
                f0 = np.floor(a0); f1 = np.floor(a1); f2 = np.floor(a2)
                t0 = a0 - f0; t1 = a1 - f1; t2 = a2 - f2
                i0 = np.int64(f0) % n; i1 = np.int64(f1) % n; i2 = np.int64(f2) % n
                j0 = (i0 + 1) % n; j1 = (i1 + 1) % n; j2 = (i2 + 1) % n
                v0 = 1.0 - t0; v1 = 1.0 - t1; v2 = 1.0 - t2
                c000 = v0 * v1 * v2; c001 = v0 * v1 * t2; c010 = v0 * t1 * v2; c011 = v0 * t1 * t2
                c100 = t0 * v1 * v2; c101 = t0 * v1 * t2; c110 = t0 * t1 * v2; c111 = t0 * t1 * t2
                for q in range(nq):
                    wq = w[p, q]
                    if wq == 0.0:
                        continue
                    o = out[q, f, s]
                    o[i0, i1, i2] += wq * c000; o[i0, i1, j2] += wq * c001
                    o[i0, j1, i2] += wq * c010; o[i0, j1, j2] += wq * c011
                    o[j0, i1, i2] += wq * c100; o[j0, i1, j2] += wq * c101
                    o[j0, j1, i2] += wq * c110; o[j0, j1, j2] += wq * c111


def _check_deposit_args(pos, weights, out):
    pos = np.asarray(pos, np.float64)
    weights = np.asarray(weights, np.float64)
    if weights.ndim != 2 or len(weights) != len(pos) or out.shape[0] != weights.shape[1]:
        raise ValueError('weights must be (m, q) with q = out.shape[0]')
    if not out.flags.c_contiguous or out.dtype != np.float64:
        raise ValueError('out must be a C-contiguous float64 array')
    return pos, weights


def deposit(pos, weights, box, n, folds, out):
    """Add the CIC + interlaced CIC deposit of particles to `out` (module doc); production kernel (numba).

    pos (m, 3) comoving positions (any real values; taken mod box); weights (m, q) float64;
    out (q, len(folds), 2, n, n, n) float64, C-contiguous, accumulated in place. Sequential loop: a given
    input gives bit-identical output (numba without fastmath: IEEE operations, no reassociation)."""
    pos, weights = _check_deposit_args(pos, weights, out)
    if out.shape[3] != n or out.shape[1] != len(folds):
        raise ValueError('out shape does not match n / folds')
    if len(pos):
        _cic_kernel(np.ascontiguousarray(np.mod(pos, box)), np.ascontiguousarray(weights), float(box),
                    np.asarray(folds, np.float64), out)


def deposit_reference(pos, weights, box, n, folds, out):
    """Independent numpy implementation of deposit() (tests only): per corner, numpy bincount."""
    pos, weights = _check_deposit_args(pos, weights, out)
    pos = np.mod(pos, box)
    m = len(pos)
    if m == 0:
        return
    size = n**3
    idx = np.empty((8, m), np.int64)
    cw = np.empty((8, m), np.float64)
    for f, fold in enumerate(folds):
        inv = float(fold)*n/box
        for s in (0, 1):
            a = pos*inv-0.5*s
            fl = np.floor(a)
            t = a-fl
            i = fl.astype(np.int64) % n
            j = (i+1) % n
            v = 1.0-t
            for c, (bx, by, bz) in enumerate(CORNERS):
                ix = j[:, 0] if bx else i[:, 0]
                iy = j[:, 1] if by else i[:, 1]
                iz = j[:, 2] if bz else i[:, 2]
                idx[c] = (ix*n+iy)*n+iz
                cw[c] = ((t[:, 0] if bx else v[:, 0])*(t[:, 1] if by else v[:, 1]))*(t[:, 2] if bz else v[:, 2])
            flat_idx = idx.reshape(-1)
            for q in range(weights.shape[1]):
                target = out[q, f, s].reshape(-1)
                target += np.bincount(flat_idx, weights=(weights[:, q][None, :]*cw).reshape(-1), minlength=size)


def particle_weights(data):
    """(m, 2) weights [Y_p, sigma_T N_e,p] in physical Mpc^2 (module doc)."""
    return np.stack([data['ComptonYParameters'],
                     SIGMA_T_MPC2*data['ElectronNumberDensities']*data['Masses']/data['Densities']], axis=1)


def heating(cfg, snap):
    """SOAP's recently-AGN-heated definition (the same call as pipeline.catalogue)."""
    soap = F.Soap(F.Store(cfg['data_root']), PL.paths(cfg, snap)[1])
    try:
        return soap.heating_filter()
    finally:
        soap.close()


def grid_identity(cfg, snap):
    """The grid's own identity: grid config, inputs, code and provenance. The halo identity is not used,
    so later halo-only config changes (mass floor, bins, rules) do not invalidate the grid."""
    keys = ['schema_version', 'data_root', 'run']
    grid = {k: v for k, v in cfg['gas_grid'].items() if k != 'retain_file_meshes'}   # retention changes no value
    code = {n: PL.sha(HERE/n) for n in ['gas_grid.py', 'pipeline.py', 'xray_io.py']}
    code.update({f'legacy/{n}': PL.sha(PL.LEGACY/n) for n in ['common.py', 'flamingo_io.py']})
    payload = dict(grid_config=dict({k: cfg[k] for k in keys}, gas_grid=grid), snapshot=snap, code=code,
                   provenance=PL.provenance(cfg, snap))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=C.json_default).encode()).hexdigest(), payload


def convention(cfg, box, a, redshift):
    n, folds = preset(cfg['gas_grid'], box)
    return dict(axes=dict(selection=SELECTIONS, field=FIELDS, fold=folds, interlace=[0, 1], grid=[n, n, n]),
                mesh_n=n, folds=folds, box_cmpc=box, scale_factor=a, redshift=redshift,
                spacing_cmpc=[box/(f*n) for f in folds],
                k_fundamental_per_cmpc=2*np.pi/box,
                k_nyquist_per_cmpc=[np.pi*f*n/box for f in folds],
                sigma_T_cm2=SIGMA_T_CM2,
                units='each node holds sum_p w_p * CIC weight in physical Mpc^2 (no division by cell volume)',
                deposit='u = (r mod L) F N / L - s/2; i0 = floor(u) mod N, i1 = (i0+1) mod N, weights (1-t, t), t = u - floor(u)',
                interlace='mesh s node (i,j,k) sits at ((i,j,k) + s/2) H_F modulo L/F, H_F = L/(F N)',
                fourier='delta(k) = [D_0 + exp(-i (kx+ky+kz) H_F/2) D_1] / 2 / prod sinc^2(k_i H_F/2), k = 2 pi F m / L; P = <Re d_a d_b*> / L^3',
                excluded='recently AGN-heated gas (SOAP RecentlyHeatedGasFilter) is read and counted, not deposited',
                shot_noise='S2_a = sum_p w_a,p^2 [physical Mpc^4] (particle_sums_w2; merged: particle_sums_w2_total); '
                           'Poisson shot noise of the auto spectrum P_aa: A_F(k) S2_a / L^3, A_F(k) = sum_{n in Z^3, '
                           'n_x+n_y+n_z even} W(k + 2 pi n/H_F)^2 / W(k)^2 (-> 1 for k << pi/H_F); same S2_a for every fold',
                selection_rule='SOAP Parameters/RecentlyHeatedGasFilter (flamingo_io.read_cell heating flag)',
                weights=dict(y_Mpc2='ComptonYParameters', sigmaT_Ne_Mpc2='sigma_T * ElectronNumberDensities * Masses / Densities'))


def _file_cells(s, file_id):
    cells = np.flatnonzero(s.cell_file == file_id)
    cells = cells[np.lexsort((s.counts[cells], s.cell_offset[cells]))]   # empty cells first at a shared offset
    starts, counts = s.cell_offset[cells], s.counts[cells]
    if len(cells) and (starts[0] != 0 or np.any(starts[1:] != starts[:-1]+counts[:-1])):
        raise ValueError(f'cells of chunk file {file_id} do not tile it contiguously')
    return cells, int(counts.sum())


def extract_file(task):
    """One chunk file: read every gas particle once, deposit the not recently heated gas (both fields)."""
    cfg, snap, file_id = task
    cpu0, wall0 = time.process_time(), time.time()
    PL.guard()
    root = PL.output(cfg, snap)
    token, _ = grid_identity(cfg, snap)
    target = root/GRID_DIR/f'gas_grid_{file_id:03d}.hdf5'
    receipt = target.with_suffix('.json')
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['identity'] != token:
            raise ValueError('Grid checkpoint identity mismatch; use a fresh output root')
        if target.exists() and old['sha256'] == PL.sha(target):
            return old
        if not target.exists() and old.get('file_mesh_deleted_after_merge'):
            return old
        raise ValueError('Grid checkpoint hash mismatch')
    target.parent.mkdir(parents=True, exist_ok=True)
    gcfg = cfg['gas_grid']
    heat = heating(cfg, snap)
    s = PL.snapshot(cfg, snap)
    box, a, redshift = s.box_size_cmpc, s.a, s.redshift
    n, folds = preset(gcfg, box)
    cells, n_expected = _file_cells(s, file_id)
    n_chunk = len(s._chunk(file_id)['PartType0/Masses'])
    if n_expected != n_chunk:
        raise ValueError(f'cells of file {file_id} hold {n_expected} particles, the chunk has {n_chunk}')
    ns = len(SELECTIONS)
    mesh = np.zeros((ns, 2, len(folds), 2, n, n, n), np.float64)
    block_sums = [[[], []] for _ in range(ns)]
    block_sums_w2 = [[[], []] for _ in range(ns)]   # BB V3: per block sum of w^2 (does not touch the mesh)
    counts = np.zeros(ns, np.int64)
    excluded = 0
    buffer, buffered = [], 0
    read_cpu = deposit_cpu = 0.

    def flush():
        nonlocal buffer, buffered, deposit_cpu, excluded
        if not buffer:
            return
        t0 = time.process_time()
        pos = np.concatenate([b[0] for b in buffer])
        w = np.concatenate([b[1] for b in buffer])
        hot = np.concatenate([b[2] for b in buffer])
        excluded += int(hot.sum())
        for k, sel in enumerate((~hot,)):          # schema 4: only the not recently heated selection
            if sel.any():
                ws = w[sel]
                deposit(pos[sel], ws, box, n, folds, mesh[k])
                counts[k] += int(sel.sum())
                for q in range(2):
                    block_sums[k][q].append(float(np.sum(ws[:, q])))
                    block_sums_w2[k][q].append(float(np.sum(ws[:, q]*ws[:, q])))
        buffer, buffered = [], 0
        deposit_cpu += time.process_time()-t0

    for i, cell in enumerate(cells):
        PL.guard()
        if s.counts[cell] == 0:
            continue
        t0 = time.process_time()
        d = s.read_cell(cell, fields=READ_FIELDS, heating=heat)
        buffer.append((d['Coordinates'], particle_weights(d), np.asarray(d['recently_heated'], bool)))
        buffered += len(d['Masses'])
        read_cpu += time.process_time()-t0
        if buffered >= gcfg['block_particles']:
            flush()
        if (i+1) % 8 == 0:   # bound HDF5 decompression caches, as pipeline.extract_file
            s.close(); s = PL.snapshot(cfg, snap)
    flush()
    s.close()
    if int(counts.sum())+excluded != n_chunk:
        raise ValueError('Deposited + excluded particles differ from the chunk file particle number')
    psums = np.array([[math.fsum(block_sums[k][q]) for q in range(2)] for k in range(ns)])
    psums_w2 = np.array([[math.fsum(block_sums_w2[k][q]) for q in range(2)] for k in range(ns)])
    msums = mesh.sum(axis=(4, 5, 6))
    rel = np.abs(msums-psums[:, :, None, None])/np.maximum(np.abs(psums[:, :, None, None]), 1e-300)
    rel[np.abs(msums-psums[:, :, None, None]) == 0] = 0.
    if rel.max() > gcfg['conservation_rtol']:
        raise RuntimeError(f'Grid sum conservation failed in file {file_id}: {rel.max():.3e}')
    write0 = time.process_time()
    conv = convention(cfg, box, a, redshift)
    temporary = target.with_suffix('.tmp')
    with h5py.File(temporary, 'w') as out:
        out.attrs['identity'] = token
        out.attrs['grid_convention'] = json.dumps(conv, default=C.json_default)
        out.attrs['heating'] = json.dumps(heat, default=C.json_default)
        out.attrs['file'] = file_id
        _write_mesh(out, mesh, gcfg)
        out.create_dataset('particle_sums', data=psums)
        out.create_dataset('particle_sums_w2', data=psums_w2)
        out.create_dataset('particle_counts', data=counts)
        out.create_dataset('excluded_recent_AGN_count', data=np.int64(excluded))
        out.create_dataset('mesh_sums', data=msums)
    temporary.replace(target)
    write_cpu = time.process_time()-write0
    result = dict(identity=token, file=file_id, cells=len(cells), particles=int(counts.sum())+excluded,
                  particles_deposited=int(counts.sum()), particles_recent_AGN_excluded=excluded, particle_sums=psums.tolist(),
                  particle_sums_w2=psums_w2.tolist(),
                  conservation_max_rel=float(rel.max()), mesh_n=n, folds=folds,
                  process_cpu_seconds=time.process_time()-cpu0, read_cpu_seconds=read_cpu,
                  deposit_cpu_seconds=deposit_cpu, write_cpu_seconds=write_cpu, seconds=time.time()-wall0,
                  max_rss_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                  uncompressed_bytes=int(mesh.nbytes), compressed_bytes=target.stat().st_size, sha256=PL.sha(target))
    PL.write_json(receipt, result)
    return result


def _write_mesh(out, mesh, gcfg):
    n = mesh.shape[-1]
    d = out.create_dataset('mesh', shape=mesh.shape, dtype='float64', chunks=(1, 1, 1, 1, n, n, n),
                           compression='gzip', compression_opts=int(gcfg['gzip_level']), shuffle=True)
    for k in range(mesh.shape[0]):
        for q in range(mesh.shape[1]):
            for f in range(mesh.shape[2]):
                for s in range(2):
                    d[k, q, f, s] = mesh[k, q, f, s]
    return d


def merge(cfg, snap):
    """Sum the per-file meshes in file order 0..n-1 (float64; deterministic), verify, write gas_grid.hdf5."""
    cpu0 = time.process_time()
    PL.guard()
    root = PL.output(cfg, snap)
    token, payload = grid_identity(cfg, snap)
    target = root/'gas_grid.hdf5'
    if target.exists():
        raise ValueError('Merged grid exists; preserve it')
    gcfg = cfg['gas_grid']
    s = PL.snapshot(cfg, snap)
    n_files, n_gas, box, a, redshift = int(s.n_chunks), int(s.n_gas_total), s.box_size_cmpc, s.a, s.redshift
    s.close()
    sources, psums, psums_w2, pcounts, pexcluded = {}, [], [], [], []
    for i in range(n_files):
        path = root/GRID_DIR/f'gas_grid_{i:03d}.hdf5'
        rec = json.loads(path.with_suffix('.json').read_text())
        if rec['identity'] != token or rec['sha256'] != PL.sha(path):
            raise ValueError(f'Incomplete or stale grid file task {i}')
        sources[path.name] = rec['sha256']
    n, folds = preset(gcfg, box)
    ns = len(SELECTIONS)
    total = np.zeros((ns, 2, len(folds), 2, n, n, n), np.float64)
    heat = None
    for i in range(n_files):
        PL.guard()
        with h5py.File(root/GRID_DIR/f'gas_grid_{i:03d}.hdf5', 'r') as part:
            if part.attrs['identity'] != token or part['mesh'].shape != total.shape:
                raise ValueError(f'grid file {i}: identity or shape differs')
            heat = part.attrs['heating'] if heat is None else heat
            if part.attrs['heating'] != heat:
                raise ValueError('heating definition differs between files')
            for k in range(ns):
                for q in range(2):
                    total[k, q] += part['mesh'][k, q]
            psums.append(part['particle_sums'][...])
            psums_w2.append(part['particle_sums_w2'][...])
            pcounts.append(part['particle_counts'][...])
            pexcluded.append(int(part['excluded_recent_AGN_count'][()]))
    psums, pcounts, pexcluded = np.array(psums), np.array(pcounts), np.array(pexcluded, np.int64)
    psums_w2 = np.array(psums_w2)
    w2_total = np.zeros((ns, 2), np.float64)
    for i in range(n_files):                   # file-order sum 0, 1, ..., n-1 (as the meshes)
        w2_total += psums_w2[i]
    w2_exact = np.array([[math.fsum(psums_w2[:, k, q]) for q in range(2)] for k in range(ns)])
    w2_diff = np.abs(w2_total-w2_exact)
    w2_rel = np.where(w2_diff == 0, 0., w2_diff/np.maximum(np.abs(w2_exact), 1e-300))
    ref = np.array([[math.fsum(psums[:, k, q]) for q in range(2)] for k in range(ns)])
    msums = total.sum(axis=(4, 5, 6))
    diff = np.abs(msums-ref[:, :, None, None])
    rel = np.where(diff == 0, 0., diff/np.maximum(np.abs(ref[:, :, None, None]), 1e-300))
    temporary = target.with_suffix('.tmp')
    with h5py.File(temporary, 'w') as out:
        out.attrs['identity'] = token
        out.attrs['grid_convention'] = json.dumps(convention(cfg, box, a, redshift), default=C.json_default)
        out.attrs['heating'] = heat
        out.attrs['sources'] = json.dumps(sources)
        out.attrs['merge_order'] = 'file 0, 1, ..., n-1 added to a zero float64 mesh'
        _write_mesh(out, total, gcfg)
        out.create_dataset('particle_sums', data=psums)
        out.create_dataset('particle_sums_w2', data=psums_w2)
        out.create_dataset('particle_sums_w2_total', data=w2_total)
        out.create_dataset('particle_counts', data=pcounts)
        out.create_dataset('excluded_recent_AGN_counts', data=pexcluded)
        out.create_dataset('mesh_sums', data=msums)
    temporary.replace(target)
    qa = dict(identity=token, sources=sources, merged_sha256=PL.sha(target),
              particles=int(pcounts.sum()+pexcluded.sum()), particles_deposited=int(pcounts.sum()),
              particles_recent_AGN_excluded=int(pexcluded.sum()), header_n_gas=n_gas, particle_sums=ref.tolist(),
              particle_sums_w2_total=w2_total.tolist(), particle_sums_w2_file_order_vs_fsum_max_rel=float(w2_rel.max()),
              conservation_max_rel=float(rel.max()), conservation_rtol=gcfg['conservation_rtol'],
              merge_cpu_seconds=time.process_time()-cpu0, merged_bytes=target.stat().st_size,
              uncompressed_bytes=int(total.nbytes))
    qa['passed'] = bool(qa['particles'] == n_gas and qa['conservation_max_rel'] < gcfg['conservation_rtol']
                        and qa['particle_sums_w2_file_order_vs_fsum_max_rel'] < gcfg['conservation_rtol'])
    PL.write_json(root/'gas_grid_verification.json', qa)
    if not qa['passed']:
        raise RuntimeError('Gas grid merge verification failed; file meshes retained')
    if not gcfg.get('retain_file_meshes', False):
        # Receipt first, then unlink: a crash in between leaves a mesh whose sha256 still matches its receipt.
        for name in sources:
            path = root/GRID_DIR/name
            rec = json.loads(path.with_suffix('.json').read_text())
            rec['file_mesh_deleted_after_merge'] = dict(merged_sha256=qa['merged_sha256'], utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            PL.write_json(path.with_suffix('.json'), rec)
            path.unlink()
    return qa


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=HERE/'config.json')
    parser.add_argument('--snap', type=int, required=True)
    parser.add_argument('--stage', choices=['extract', 'merge'], required=True)
    parser.add_argument('--file', type=int)
    args = parser.parse_args()
    cfg = PL.load_config(args.config)
    if 'gas_grid' not in cfg:
        raise ValueError('config has no gas_grid block')
    if args.stage == 'extract':
        if args.file is not None:
            print(json.dumps(extract_file((cfg, args.snap, args.file))), flush=True)
            return
        s = PL.snapshot(cfg, args.snap)
        count = int(s.n_chunks)
        s.close()
        with ProcessPoolExecutor(max_workers=cfg['workers']) as pool:
            for result in pool.map(extract_file, [(cfg, args.snap, i) for i in range(count)]):
                print(json.dumps({k: result[k] for k in ('file', 'particles', 'process_cpu_seconds', 'conservation_max_rel')}), flush=True)
    else:
        print(json.dumps(merge(cfg, args.snap)), flush=True)


if __name__ == '__main__':
    main()
