"""Contract tests of gas_grid.py (BB J2_v2_gas_grid, 2026-11-19) on tiny synthetic data.

  python -B test_gas_grid.py        (laptop: 2 threads, tiny arrays; no FLAMINGO data are read)

Covered: CIC deposit vs a per-particle brute-force loop (periodic wrap, positions outside [0, L), folding by
r mod L/F), interlacing (real-space half-cell shift and the Fourier phase convention), sum conservation,
merge additivity across files with a deterministic order, the file task + merge end to end on a fake
two-file snapshot (selections, counts, resume), and that nothing else changes: the halo-extraction code
hashes equal the H3 final receipt, the halo identity ignores the gas_grid block, and the grid stages only
add grid_files/, gas_grid.hdf5 and gas_grid_verification.json to an output root.
Schema 4 (BB V1_v2_xray_grid_update, 2026-11-24): only the not recently AGN-heated gas is deposited (one selection);
heated particles are counted, never deposited, and changing their weights leaves every mesh bitwise unchanged.
pipeline.py changed in V1 (fourth X-ray sum), so its expected hash is the V1 receipt value; every other halo module
keeps its H3 hash.
BB V3_w2_wording (2026-11-25, user "Ok, add it"): per-file sums of squared weights 'particle_sums_w2' (per field) equal a
brute-force math.fsum of w^2 over the deposited particles; the merged 'particle_sums_w2_total' is the file-order sum of the
per-file values (bitwise); every pre-V3 output (meshes, particle sums, counts, mesh sums) is bitwise the pre-V3 runner's
(pinned digest PRE_V3_GRID_DIGEST); the documented shot-noise term A_F(k) S2 / L^3 is recovered from random particles.
BB S5_schema5 (2026-11-25, extraction schema 5): pipeline.py (X-ray sum L_X T dropped, per-shell noise sums) and
cleanup_checkpoints.py (noise-sum conservation) changed, and the post-processing modules (noise-corrected covariance,
small-subset weights); their S5 hashes are pinned in S5_SCHEMA5, which overrides the H3/R1 values. gas_grid.py is unchanged;
its grid identity changes only through schema_version (a grid_identity key), and every mesh value is unchanged
(PRE_V3_GRID_DIGEST still holds).
BB C1_lau_covariance_fix (2026-11-26) changed only postrules.py (post-processing, no identity); its hash is pinned in
C1_LAU_COVARIANCE, which overrides the S5 value.
"""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import pipeline as PL
import gas_grid as G

HERE = Path(__file__).resolve().parent
# sha256 of the halo-extraction code in BB tests/H3_v2_review/receipts/runner_final_20261118T154307Z.sha256, except
# pipeline.py: schema 4 (BB V1_v2_xray_grid_update, receipts/runner_v1_xray_grid_*.sha256; H3 value 56bc2dcc..., V1 gate value
# cbfb9317... before the storage_note string 'three' -> 'four X-ray-weighted quantities', no computation changed)
H3_FINAL = {
    'pipeline.py': 'b9a9e2e46ca60a187a7101cf05f6b507eb409aee1f426b0082ed2ec608b68bdd',
    'physics.py': '2d7a85536a20d0d0a5823f5414e89e659fc7a6835e720b742d8cb6559689a47d',
    'xray_io.py': '88a3b0707f0d774ad860db3c61524d90dd8f53cc8ee4b812630328e0709c91d5',
    'truncation.py': '40013ea312ade20e5cff3621c9ce51fa27c65a4c5b05415cf599dcd8d583fb65',
    'cleanup_checkpoints.py': 'c3b3f2bc24936b7a79b3e32edfc0c4790ca49e8a63651ea3affdc1bc892196fe',
    'radius_references.json': 'b10b6dcf41b8102a6501a21ff05cabf4e90203c483970492a5f90211e5a0ea1f',
}
# BB R1_postprocessing_weights_median_scatter (2026-11-25) changed the post-processing modules only (stacking options,
# stack statistics, Lau+25 covariance; none of them is hashed into an extraction or grid identity). Their H3/V3 values
# were postprocess.py 781a91ca..., postrules.py 8b254328..., prepare_inputs.py 7985dcb3...; the R1 values are pinned here.
R1_POSTPROCESSING = {
    'postprocess.py': '30bb15efa43aa44dfbc618b21f6f5702b659b6ed982c09351850a8de86f876e5',
    'postrules.py': 'b25a45c5916cb9120bd8f2625973087400641acb266707bc4decacee21a5f5d2',
    'prepare_inputs.py': '88c42a939cdcd099427ea62d1d39fb2c46300f91b2793e23993eafba1a254eb0',
}
# BB S5_schema5 (2026-11-25): extraction schema 5 and the noise-corrected covariance. Earlier values: pipeline.py b9a9e2e4...
# (V1/R1), cleanup_checkpoints.py c3b3f2bc... (H3), postprocess.py 30bb15ef..., postrules.py b25a45c5..., prepare_inputs.py
# 88c42a93... (R1). physics.py, xray_io.py, truncation.py and radius_references.json keep their H3 values.
S5_SCHEMA5 = {
    'pipeline.py': 'fee66378227e13cd7b3b461b55df4c03d043bc1e8aa4ce985cf8f2bbea98cb80',
    'cleanup_checkpoints.py': '7897b83a3606a77acbd907a06f6c25b903248529c79729c855391ca6da9f798a',
    'postprocess.py': '583d7e22a9e2460f380c30c4dbb4f34d1185a8d2b970779bc04819b6c7e14abb',
    'postrules.py': 'c72ca0ad01f7680162578c48685ee973f42b0a67300522a037417ff663eda8e8',
    'prepare_inputs.py': 'cca427e34be4716ebfccb256c6872749171a951ac0cbc5fa0a6ffd648b810819',
}
# BB C1_lau_covariance_fix (2026-11-26): post-processing only, postrules.py (same-shell P-n_e cross-noise term, PSD guard,
# minimum haloes per dimension of the Lau+25 intrinsic covariance). Earlier value: postrules.py c72ca0ad... (S5).
C1_LAU_COVARIANCE = {
    'postrules.py': 'ca0225b24c07dba60cf73d0041494db69daeda6ada1ab9cfafcfb7b7ae326e8f',
}
CFG = json.loads((HERE/'config.json').read_text())
# BB V3_w2_wording: grid_digest() of the seed-7 fake snapshot run by fake_grid_digest(), computed with the PRE-V3 runner
# (receipts/runner_t1_inner16_20261124T191138Z.sha256) on the laptop and on maas (BB tests/V3_w2_wording/out/pin_*.json).
PRE_V3_GRID_DIGEST = '3d245aa53e1168fb753c6e2fdd9eaa18534a8b563e07fae16906892f94965f4d'


def brute(pos, w, box, n, folds, via_fold_modulo=False):
    """Per-particle reference: explicit Python floats, math.floor and modulo; (len(folds), 2, n, n, n)."""
    out = np.zeros((len(folds), 2, n, n, n))
    for f, fold in enumerate(folds):
        h = box/(fold*n)
        for p in range(len(pos)):
            for s in (0, 1):
                base, frac = [], []
                for ax in range(3):
                    r = math.fmod(float(pos[p, ax]), box)
                    r = r+box if r < 0 else r
                    if via_fold_modulo:                       # docstring claim: floor(u) mod N = floor((r mod L/F)/H)
                        u = math.fmod(r, box/fold)/h-0.5*s
                    else:
                        u = r*(fold*n/box)-0.5*s
                    fl = math.floor(u)
                    base.append(fl % n)
                    frac.append(u-fl)
                for bx in (0, 1):
                    for by in (0, 1):
                        for bz in (0, 1):
                            wt = ((frac[0] if bx else 1-frac[0])*(frac[1] if by else 1-frac[1]))*(frac[2] if bz else 1-frac[2])
                            out[f, s, (base[0]+bx) % n, (base[1]+by) % n, (base[2]+bz) % n] += w[p]*wt
    return out


def grid_digest(root, n_files=2):
    """sha256 over the pre-V3 datasets (mesh, particle_sums, particle_counts, excluded counts, mesh_sums) of the merged
    grid and of every file mesh, in a fixed order with dtype and shape."""
    h = hashlib.sha256()
    names = ['gas_grid.hdf5']+[f'grid_files/gas_grid_{i:03d}.hdf5' for i in range(n_files)]
    for name in names:
        excl = 'excluded_recent_AGN_counts' if name == 'gas_grid.hdf5' else 'excluded_recent_AGN_count'
        with h5py.File(root/name, 'r') as f:
            for key in ('mesh', 'particle_sums', 'particle_counts', excl, 'mesh_sums'):
                a = np.ascontiguousarray(f[key][...])
                h.update(f'{name}:{key}:{a.dtype.str}:{a.shape}'.encode())
                h.update(a.tobytes())
    return h.hexdigest()


def run_fake_grid(root, cfg, Snap, files):
    """extract_file for each file, merge when all files are done, then one resume call (module-level helper)."""
    with patch.object(PL, 'output', lambda c, s: root), patch.object(PL, 'snapshot', lambda c, s: Snap()), \
            patch.object(PL, 'guard', lambda: None), patch.object(PL, 'provenance', lambda c, s: {}), \
            patch.object(G, 'heating', lambda c, s: dict(a_limit=0.9, tmin_k=1e7, tmax_k=1e10)):
        receipts = [G.extract_file((cfg, 77, f)) for f in files]
        qa = G.merge(cfg, 77) if len(files) == Snap.n_chunks else None
        again = G.extract_file((cfg, 77, files[0]))               # resume: returns the stored receipt
    return receipts, qa, again


def fake_grid_digest():
    """The seed-7 two-file fake snapshot of test_file_tasks_merge_end_to_end_and_nothing_else_changes, run end to end
    with retain_file_meshes true; returns grid_digest of the products (used to pin the pre-V3 outputs)."""
    Snap, _ = fake_snapshot(np.random.default_rng(7))
    cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=8, folds=[1, 4])},
                                  block_particles=50, gzip_level=1, retain_file_meshes=True))
    with tempfile.TemporaryDirectory(dir='/tmp') as work:
        root = Path(work)/'0077'
        run_fake_grid(root, cfg, Snap, [0, 1])
        return grid_digest(root)


def interlaced_auto_power(mesh2, box, n, fold):
    """P(k) = |delta(k)|^2 / L^3 on the full FFT grid with the module's convention (delta = [D_0 + exp(-i (k_x+k_y+k_z)
    H_F/2) D_1] / 2 / W(k), W = prod sinc^2(k_i H_F/2), sinc(x) = sin(x)/x, k = 2 pi F m / L with signed m), and the
    aliasing factor A_F(k) = sum over n in {-3..3}^3 with even n_x+n_y+n_z of W(k + 2 pi n/H_F)^2 / W(k)^2."""
    h = box/(fold*n)
    k1 = 2*np.pi*fold*np.fft.fftfreq(n, 1./n)/box
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')

    def win(ax, ay, az):
        return (np.sinc(ax*h/2/np.pi)*np.sinc(ay*h/2/np.pi)*np.sinc(az*h/2/np.pi))**2
    w0 = win(kx, ky, kz)
    d0, d1 = np.fft.fftn(mesh2[0]), np.fft.fftn(mesh2[1])
    delta = 0.5*(d0+np.exp(-1j*(kx+ky+kz)*h/2)*d1)/w0
    alias = np.zeros_like(w0)
    g = 2*np.pi/h
    for nx in range(-3, 4):
        for ny in range(-3, 4):
            for nz in range(-3, 4):
                if (nx+ny+nz) % 2 == 0:
                    alias += win(kx+g*nx, ky+g*ny, kz+g*nz)**2
    m = np.fft.fftfreq(n, 1./n)
    mx, my, mz = np.meshgrid(m, m, m, indexing='ij')
    return np.abs(delta)**2/box**3, alias/w0**2, np.maximum(np.maximum(np.abs(mx), np.abs(my)), np.abs(mz))


def dft_exact(pos, w, k):
    return np.sum(w*np.exp(-1j*(pos@k)))


class GasGridDeposit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261119)
        self.box, self.n, self.folds = 10., 8, [1, 2, 4]
        pos = rng.uniform(0, self.box, (150, 3))
        pos[:6] = [[0., 0., 0.], [self.box*(1-1e-15), 5., 5.], [-1e-3, 9.9999, 3.], [10.2, -0.3, 20.7],
                   [1.25, 2.5, 3.75], [9.99, 0.01, 4.999]]      # node positions, wrap, outside [0, L)
        self.pos, self.w = pos, rng.uniform(0.5, 2., 150)

    def deposit(self, pos, w, folds=None):
        folds = folds or self.folds
        out = np.zeros((1, len(folds), 2, self.n, self.n, self.n))
        G.deposit(pos, w[:, None], self.box, self.n, folds, out)
        return out[0]

    def test_deposit_matches_bruteforce_with_wrap_and_folding(self):
        mesh = self.deposit(self.pos, self.w)
        for via in (False, True):
            ref = brute(self.pos, self.w, self.box, self.n, self.folds, via_fold_modulo=via)
            err = np.max(np.abs(mesh-ref))/np.max(np.abs(ref))
            self.assertLess(err, 1e-12, f'fold modulo route={via}: {err}')

    def test_numba_kernel_matches_independent_numpy_implementation(self):
        rng = np.random.default_rng(5)
        pos = rng.uniform(-3, 13, (5000, 3))
        w = rng.uniform(0, 1, (5000, 2))
        a = np.zeros((2, 3, 2, self.n, self.n, self.n))
        b = np.zeros_like(a)
        G.deposit(pos, w, self.box, self.n, self.folds, a)
        G.deposit_reference(pos, w, self.box, self.n, self.folds, b)
        self.assertLess(np.max(np.abs(a-b))/np.max(np.abs(b)), 1e-13)

    def test_sum_conservation(self):
        mesh = self.deposit(self.pos, self.w)
        total = math.fsum(self.w)
        for f in range(len(self.folds)):
            for s in (0, 1):
                self.assertLess(abs(mesh[f, s].sum()/total-1), 1e-13)

    def test_interlacing_is_a_half_cell_shift(self):
        for fold in self.folds:
            h = self.box/(fold*self.n)
            a = self.deposit(self.pos, self.w, [fold])
            b = self.deposit(self.pos-h/2, self.w, [fold])
            self.assertLess(np.max(np.abs(a[0, 1]-b[0, 0]))/np.max(a), 1e-12)

    def test_interlaced_fourier_convention(self):
        """delta(k) = [D0 + exp(-i(kx+ky+kz)H/2) D1]/2/W recovers sum_p w_p exp(-i k.r_p) for a smooth density;
        the opposite phase sign does not (module doc of gas_grid)."""
        rng = np.random.default_rng(3)
        box, n = 10., 16
        m = np.array([3, 1, 2])
        x = rng.uniform(0, box, (400000, 3))
        dens = 1+0.8*np.cos(2*np.pi*(x@m)/box)
        x = x[rng.uniform(0, 1.8, len(x)) < dens][:120000]
        w = np.ones(len(x))
        out = np.zeros((1, 1, 2, n, n, n))
        G.deposit(x, w[:, None], box, n, [1], out)
        h = box/n
        d0, d1 = (np.fft.fftn(out[0, 0, s]) for s in (0, 1))
        k = 2*np.pi*m/box
        win = np.prod(np.sinc(k*h/2/np.pi)**2)
        good = 0.5*(d0[tuple(m)]+np.exp(-1j*k.sum()*h/2)*d1[tuple(m)])/win
        bad = 0.5*(d0[tuple(m)]+np.exp(+1j*k.sum()*h/2)*d1[tuple(m)])/win
        exact = dft_exact(x, w, k)
        self.assertLess(abs(good/exact-1), 0.01)
        self.assertGreater(abs(bad/exact-1), 0.2)

    def test_merge_additivity_and_deterministic_order(self):
        parts = np.array_split(np.arange(len(self.w)), 3)
        meshes = [self.deposit(self.pos[p], self.w[p]) for p in parts]
        whole = self.deposit(self.pos, self.w)
        merged = np.zeros_like(whole)
        for mesh in meshes:
            merged += mesh
        self.assertLess(np.max(np.abs(merged-whole))/np.max(whole), 1e-13)
        again = ((np.zeros_like(whole)+meshes[0])+meshes[1])+meshes[2]
        self.assertTrue(np.array_equal(merged, again))
        self.assertTrue(np.array_equal(self.deposit(self.pos, self.w), whole))   # bit-identical rerun

    def test_shot_noise_term_of_auto_spectrum(self):
        """BB V3: for random (Poisson) particles with lognormal weights, the mean over modes with max |m_i| <= N/4 of
        P_aa(k) / (A_F(k) S2 / L^3) is 1 (statistical error about 2 %), for folds 1 and 4; the wrong normalisation
        (sum w)^2 / n_particles / L^3 is off by about e = 2.7."""
        rng = np.random.default_rng(20261125)
        box, n, folds = 10., 32, [1, 4]
        pos = rng.uniform(0, box, (40000, 3))
        w = rng.lognormal(0., 1., len(pos))
        out = np.zeros((1, len(folds), 2, n, n, n))
        G.deposit(pos, w[:, None], box, n, folds, out)
        s2 = math.fsum(w*w)
        for f, fold in enumerate(folds):
            p, alias, mmax = interlaced_auto_power(out[0, f], box, n, fold)
            sel = (mmax > 0) & (mmax <= n//4)
            ratio = float(np.mean(p[sel]/(alias[sel]*s2/box**3)))
            wrong = float(np.mean(p[sel]/(alias[sel]*math.fsum(w)**2/len(w)/box**3)))
            self.assertLess(abs(ratio-1), 0.08, (fold, ratio))
            self.assertGreater(wrong, 2.)
            self.assertLess(float(np.max(np.abs(alias[sel]-1))), 0.05)

    def test_presets_and_config_axes(self):
        g = CFG['gas_grid']
        self.assertEqual(G.preset(g, 1000.), (128, [1, 4, 16, 64, 256]))
        self.assertEqual(G.preset(g, 2800.), (128, [1, 4, 16, 64, 256, 1024]))
        with self.assertRaises(ValueError):
            G.preset(g, 681.)
        with self.assertRaises(ValueError):
            G.preset(dict(g, fields=['y_Mpc2']), 1000.)


def fake_snapshot(rng, box=12., n_cell_side=3, n_files=2):
    """Cells of a 3^3 grid, split over two files with permuted offsets; particles inside their cells (plus a pad)."""
    n_cell = n_cell_side**3
    size = box/n_cell_side
    ijk = np.stack(np.unravel_index(np.arange(n_cell), (n_cell_side,)*3), 1)
    centres = (ijk+.5)*size
    cell_file = np.arange(n_cell) % n_files
    counts = rng.integers(0, 60, n_cell)
    counts[3] = 0                                               # an empty cell
    offset = np.zeros(n_cell, np.int64)
    parts = {}
    for f in range(n_files):
        mine = np.flatnonzero(cell_file == f)
        order = rng.permutation(mine)                           # file order differs from cell-id order
        offset[order] = np.concatenate([[0], np.cumsum(counts[order])[:-1]])
        tot = int(counts[mine].sum())
        pos = np.zeros((tot, 3))
        for c in mine:
            pos[offset[c]:offset[c]+counts[c]] = centres[c]+rng.uniform(-.55*size, .55*size, (counts[c], 3))
        parts[f] = dict(Coordinates=pos, ComptonYParameters=rng.uniform(1e-9, 3e-9, tot),
                        ElectronNumberDensities=rng.uniform(1e60, 5e60, tot), Masses=rng.uniform(.5, 2, tot)*1e9,
                        Densities=rng.uniform(1e13, 3e13, tot), recently_heated=rng.random(tot) < .15)
        parts[f]['recently_heated'][:3] = True                  # every file has heated gas

    class Snap:
        a, redshift, box_size_cmpc, n_chunks = 1., 0., box, n_files

        def __init__(self):
            self.cell_file, self.cell_offset, self.counts = cell_file, offset, counts
            self.n_gas_total = int(counts.sum())

        def _chunk(self, f):
            return {'PartType0/Masses': parts[f]['Masses']}

        def read_cell(self, c, fields=(), heating=None):
            f, a, b = cell_file[c], offset[c], offset[c]+counts[c]
            return {k: v[a:b] for k, v in parts[f].items()}

        def close(self):
            pass
    return Snap, parts


class GasGridTask(unittest.TestCase):
    def run_grid(self, root, cfg, Snap, files):
        return run_fake_grid(root, cfg, Snap, files)

    def test_file_tasks_merge_end_to_end_and_nothing_else_changes(self):
        rng = np.random.default_rng(7)
        Snap, parts = fake_snapshot(rng)
        box = Snap.box_size_cmpc
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(box): dict(mesh_n=8, folds=[1, 4])},
                                      block_particles=50, gzip_level=1, retain_file_meshes=True))
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            root = Path(work)/'0077'
            (root/'files').mkdir(parents=True)
            existing = {'files/file_000.hdf5': b'halo checkpoint', 'shell_sums.hdf5': b'merged halo sums',
                        'catalogue.json': b'{"identity": "halo"}', 'files/file_000.json': b'{}'}
            for name, data in existing.items():
                (root/name).write_bytes(data)
            before = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in existing}
            receipts, qa, again = self.run_grid(root, cfg, Snap, [0, 1])
            after = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in existing}
            self.assertEqual(before, after)
            new = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and str(p.relative_to(root)) not in existing)
            self.assertEqual(new, ['gas_grid.hdf5', 'gas_grid_verification.json', 'grid_files/gas_grid_000.hdf5',
                                   'grid_files/gas_grid_000.json', 'grid_files/gas_grid_001.hdf5', 'grid_files/gas_grid_001.json'])
            self.assertEqual(again, receipts[0])
            self.assertTrue(qa['passed'])
            self.assertLess(qa['conservation_max_rel'], 1e-13)
            with h5py.File(root/'gas_grid.hdf5', 'r') as f:
                merged = f['mesh'][...]
                conv = json.loads(f.attrs['grid_convention'])
                merged_w2, merged_w2_total = f['particle_sums_w2'][...], f['particle_sums_w2_total'][...]
            files, files_w2 = [], []
            for i in range(2):
                with h5py.File(root/'grid_files'/f'gas_grid_{i:03d}.hdf5', 'r') as f:
                    files.append(f['mesh'][...])
                    files_w2.append(f['particle_sums_w2'][...])
            self.assertTrue(np.array_equal(merged, (np.zeros_like(merged)+files[0])+files[1]))   # exact file-order sum
            self.assertEqual(grid_digest(root), PRE_V3_GRID_DIGEST)                               # pre-V3 outputs unchanged
        # BB V3: sums of w^2 per file = brute force over the deposited particles; merge = file-order sum (bitwise)
        self.assertEqual(merged_w2.shape, (2, 1, 2))
        self.assertTrue(np.array_equal(merged_w2, np.array(files_w2)))
        self.assertTrue(np.array_equal(merged_w2_total, (np.zeros((1, 2))+files_w2[0])+files_w2[1]))
        self.assertEqual(qa['particle_sums_w2_total'], merged_w2_total.tolist())
        self.assertLess(qa['particle_sums_w2_file_order_vs_fsum_max_rel'], 1e-15)
        for f in range(2):
            p = parts[f]
            keep = ~p['recently_heated']
            w = [p['ComptonYParameters'][keep], G.SIGMA_T_MPC2*p['ElectronNumberDensities'][keep]*p['Masses'][keep]/p['Densities'][keep]]
            for q in range(2):
                brute_w2 = math.fsum(float(x)*float(x) for x in w[q])
                self.assertLess(abs(files_w2[f][0, q]/brute_w2-1), 1e-12, (f, q))
                self.assertEqual(receipts[f]['particle_sums_w2'][0][q], files_w2[f][0, q])
        self.assertIn('shot_noise', conv)
        self.assertEqual(conv['axes']['selection'], G.SELECTIONS)
        self.assertEqual(G.SELECTIONS, ['not_recent_AGN'])
        self.assertEqual(merged.shape[:2], (1, 2))
        self.assertNotIn('all_gas', conv)
        # brute-force reference: every NOT recently heated particle of both files, deposited at once
        ref = np.zeros_like(merged)
        n_hot = 0
        for f in range(2):
            p = parts[f]
            w = np.stack([p['ComptonYParameters'], G.SIGMA_T_MPC2*p['ElectronNumberDensities']*p['Masses']/p['Densities']], 1)
            hot = p['recently_heated']
            n_hot += int(hot.sum())
            for q in range(2):
                ref[0, q] += brute(p['Coordinates'][~hot], w[~hot, q], box, 8, [1, 4])
        self.assertLess(np.max(np.abs(merged-ref)/np.max(np.abs(ref), axis=(2, 3, 4, 5, 6), keepdims=True)), 1e-12)
        self.assertGreater(n_hot, 0)
        self.assertEqual(sum(r['particles'] for r in receipts), Snap().n_gas_total)
        self.assertEqual(sum(r['particles_recent_AGN_excluded'] for r in receipts), n_hot)
        self.assertEqual(sum(r['particles_deposited'] for r in receipts), Snap().n_gas_total-n_hot)
        self.assertEqual((qa['particles'], qa['particles_recent_AGN_excluded']), (Snap().n_gas_total, n_hot))

    def test_heated_gas_is_never_deposited(self):
        """Schema 4: scaling the weights of recently heated particles by 1e6 changes no mesh value, no particle sum and
        no count of deposited particles (bitwise), while scaling one kept particle does."""
        rng = np.random.default_rng(12)
        Snap, parts = fake_snapshot(rng)
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=8, folds=[1, 4])},
                                      retain_file_meshes=True))
        out = {}
        for name in ('base', 'heated_scaled', 'kept_scaled'):
            if name == 'heated_scaled':
                for p in parts.values():
                    h = p['recently_heated']
                    p['ComptonYParameters'][h] *= 1e6
                    p['ElectronNumberDensities'][h] *= 1e6
            if name == 'kept_scaled':
                p = parts[0]
                i = int(np.flatnonzero(~p['recently_heated'])[0])
                p['ComptonYParameters'][i] *= 2.
            with tempfile.TemporaryDirectory(dir='/tmp') as work:
                root = Path(work)/'0077'
                receipts, qa, _ = self.run_grid(root, cfg, Snap, [0, 1])
                with h5py.File(root/'gas_grid.hdf5', 'r') as f:
                    out[name] = (f['mesh'][...], f['particle_sums'][...], f['particle_counts'][...],
                                 f['excluded_recent_AGN_counts'][...], f['particle_sums_w2'][...],
                                 f['particle_sums_w2_total'][...])
        for k in range(6):
            self.assertTrue(np.array_equal(out['base'][k], out['heated_scaled'][k]), k)
        self.assertFalse(np.array_equal(out['base'][0], out['kept_scaled'][0]))
        self.assertFalse(np.array_equal(out['base'][5], out['kept_scaled'][5]))       # a kept particle enters S2
        self.assertTrue(np.all(out['base'][3] > 0))

    def test_sum_w2_three_files_merge_is_file_order_sum(self):
        """BB V3: three files; per-file particle_sums_w2 = brute-force fsum of w^2 over the not recently heated particles
        (<= 1e-12), merged per-file values bitwise the file values, total bitwise ((0 + S_0) + S_1) + S_2; a different
        addition order is not required to be bitwise equal, only within 1e-15 of math.fsum."""
        rng = np.random.default_rng(21)
        Snap, parts = fake_snapshot(rng, n_files=3)
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=4, folds=[1])},
                                      block_particles=37, retain_file_meshes=False))
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            root = Path(work)/'0077'
            receipts, qa, again = self.run_grid(root, cfg, Snap, [0, 1, 2])
            with h5py.File(root/'gas_grid.hdf5', 'r') as f:
                per_file, total = f['particle_sums_w2'][...], f['particle_sums_w2_total'][...]
        self.assertTrue(qa['passed'])
        self.assertIn('particle_sums_w2', again)                       # kept in the receipt after the mesh is deleted
        expect = np.zeros((1, 2))
        for f in range(3):
            self.assertTrue(np.array_equal(per_file[f], np.array(receipts[f]['particle_sums_w2'])))
            expect = expect+per_file[f]
            p = parts[f]
            keep = ~p['recently_heated']
            w = np.stack([p['ComptonYParameters'], G.SIGMA_T_MPC2*p['ElectronNumberDensities']*p['Masses']/p['Densities']], 1)[keep]
            for q in range(2):
                self.assertLess(abs(per_file[f, 0, q]/math.fsum(w[:, q]**2)-1), 1e-12)
        self.assertTrue(np.array_equal(total, expect))
        self.assertLess(max(abs(total[0, q]/math.fsum(per_file[:, 0, q])-1) for q in range(2)), 1e-15)

    def test_retain_false_deletes_only_file_meshes_after_verified_merge(self):
        rng = np.random.default_rng(8)
        Snap, _ = fake_snapshot(rng)
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=4, folds=[1])},
                                      retain_file_meshes=False))
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            root = Path(work)/'0077'
            receipts, qa, again = self.run_grid(root, cfg, Snap, [0, 1])
            left = sorted(p.name for p in (root/'grid_files').iterdir())
            self.assertEqual(left, ['gas_grid_000.json', 'gas_grid_001.json'])
            self.assertTrue((root/'gas_grid.hdf5').exists())
            self.assertIn('file_mesh_deleted_after_merge', again)

    def test_crash_between_receipt_mark_and_unlink_resumes_cleanly(self):
        rng = np.random.default_rng(10)
        Snap, _ = fake_snapshot(rng)
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=4, folds=[1])},
                                      retain_file_meshes=False))
        real_unlink = Path.unlink
        with tempfile.TemporaryDirectory(dir='/tmp') as work:
            root = Path(work)/'0077'

            def failing_unlink(self, *a, **k):
                if self.name.startswith('gas_grid_') and self.suffix == '.hdf5':
                    raise OSError('simulated crash before the unlink')
                return real_unlink(self, *a, **k)
            with patch.object(Path, 'unlink', failing_unlink):
                with self.assertRaises(OSError):
                    self.run_grid(root, cfg, Snap, [0, 1])
            rec = json.loads((root/'grid_files'/'gas_grid_000.json').read_text())
            self.assertIn('file_mesh_deleted_after_merge', rec)               # marked first ...
            self.assertTrue((root/'grid_files'/'gas_grid_000.hdf5').exists())   # ... mesh still there and consistent
            with patch.object(PL, 'output', lambda c, s: root), patch.object(PL, 'snapshot', lambda c, s: Snap()), \
                    patch.object(PL, 'guard', lambda: None), patch.object(PL, 'provenance', lambda c, s: {}):
                self.assertEqual(G.extract_file((cfg, 77, 0))['sha256'], rec['sha256'])
            self.assertTrue(json.loads((root/'gas_grid_verification.json').read_text())['passed'])

    def test_conservation_failure_stops_the_task(self):
        rng = np.random.default_rng(9)
        Snap, _ = fake_snapshot(rng)
        cfg = dict(CFG, gas_grid=dict(CFG['gas_grid'], presets={str(Snap.box_size_cmpc): dict(mesh_n=4, folds=[1])}))
        broken = G.deposit

        def lossy(pos, weights, box, n, folds, out):
            broken(pos, weights, box, n, folds, out)
            out[0, 0, 0, 0, 0, 0] *= 1.001
        with tempfile.TemporaryDirectory(dir='/tmp') as work, patch.object(G, 'deposit', lossy):
            with self.assertRaises(RuntimeError):
                self.run_grid(Path(work)/'0077', cfg, Snap, [0])


class CampaignPlan(unittest.TestCase):
    def test_plan_adds_grid_stages_after_the_halo_merge(self):
        import run_campaign
        with tempfile.TemporaryDirectory() as work:
            cfg = dict(output_root=work, snapshots=[74], retain_file_checkpoints=True)
            with patch.object(PL, 'load_config', return_value=cfg), \
                    patch('sys.argv', ['run_campaign.py', '--plan']), patch('builtins.print') as printed:
                run_campaign.main()
        commands = [c.args[0] for c in printed.call_args_list if c.args and '--snap' in c.args[0]]
        stages = [c.split('--stage ')[1].split()[0] if '--stage' in c else 'cleanup' for c in commands]
        scripts = [Path(c.split()[2]).name for c in commands]
        self.assertEqual(stages, ['catalogue', 'extract', 'merge', 'extract', 'merge', 'prepare', 'cleanup'])
        self.assertEqual(scripts, ['pipeline.py']*3+['gas_grid.py']*2+['pipeline.py', 'cleanup_checkpoints.py'])


class HaloProductsUnchanged(unittest.TestCase):
    def test_halo_extraction_code_hashes_equal_h3_final(self):
        for name, value in {**H3_FINAL, **R1_POSTPROCESSING, **S5_SCHEMA5, **C1_LAU_COVARIANCE}.items():
            self.assertEqual(PL.sha(HERE/name), value, name)

    def test_halo_identity_ignores_gas_grid_block(self):
        PL._IDENTITY_CACHE.clear()
        with patch.object(PL, 'provenance', lambda c, s: {}):
            a = PL.identity(CFG, 77)[0]
            PL._IDENTITY_CACHE.clear()
            b = PL.identity({k: v for k, v in CFG.items() if k != 'gas_grid'}, 77)[0]
            PL._IDENTITY_CACHE.clear()
            c = PL.identity(dict(CFG, gas_grid=dict(CFG['gas_grid'], block_particles=7)), 77)[0]
        PL._IDENTITY_CACHE.clear()
        self.assertEqual(a, b)
        self.assertEqual(a, c)


if __name__ == '__main__':
    unittest.main(verbosity=2)
