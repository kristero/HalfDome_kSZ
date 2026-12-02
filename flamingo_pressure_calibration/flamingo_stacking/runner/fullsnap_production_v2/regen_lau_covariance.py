"""Covariance-only regeneration of stack_statistics.hdf5 with the BB C1 postrules (BB RG2_cov_regen, 2026-11-30).

Why. The schema-5 campaign products (stage 0: nine L1_m9 outputs; stage 1: 0027, 0017, 0075) hold stack_statistics.hdf5
written by the S5 postrules (sha256 c72ca0ad...), whose particle-noise-corrected Lau+25 covariance C_intrinsic /
corr_intrinsic is invalid (BB S5_schema5c_check: negative eigenvalues, |corr| > 1). BB C1_lau_covariance_fix replaced
postrules.lau_covariance (receipt runner_c1_laucov_20261126T094139Z.sha256, postrules ca0225b2...). Rerunning
'pipeline.py --stage prepare' would redo every stack (4.4-22.8 CPU h per output, BB V0_stage0_verify anomaly A1) and open
fitting_inputs.hdf5 in r+ mode (weights/ and views/ rewritten: its sha256 chain breaks, anomaly A2).

What. This entry point recomputes ONLY the groups bins/<label>/covariance of stack_statistics.hdf5, from the stored
per-halo inputs of fitting_inputs.hdf5 opened READ-ONLY ('r'), with the statements of the covariance block of
prepare_inputs.stack_products (same inputs, same calls: physics.rebin_density, postrules.covariance_shells,
postrules.rebin_noise_var, postrules.lau_covariance, same datasets/attributes written). Every other object of the old
file (stacks, errors, halo_index, edges, every attribute) is copied with HDF5 H5Ocopy (h5py Group.copy: the same stored
bytes). Root attributes: covariance_options is rewritten (the C1 postrules.covariance_options(cfg), as a full C1 prepare
writes it); covariance_code_sha256_postrules and covariance_regeneration are added; code_sha256_postrules is kept (it
names the postrules that wrote the stacks, whose code C1 did not change).

Inputs per halo h of a bin (rows of fitting_inputs.hdf5 with lo - 1e-10 <= log10 M200c < hi - 1e-10, as stack_products):
  P/a2ii, E/a2ii       f^P_hj = P_e/P200 and f^E_hj = n_e mu_XGP/(rho_crit f_b) on the 109 storage shells j
  counts/a2ii          particle count c_hj (Braspenning+24 empty-shell rule of the covariance shells)
  noise_var/{P,E}/a2ii var_hj = S2_hj / D_hj^2, the per-halo particle-noise variance of f_hj (schema 5)
  haloes/m200c, haloes/block (64-block jackknife label), haloes/weight (must be 1)
Bins: labels and mass limits of the old file's bins/<label> attributes, checked against radius_comparison.json
(stacking.stack_statistics.bins) and the old file's halo_index. Shell cut: radius_references.json global_fixed (P, E), the
Braspenning+24 rule cfg['inner_edge_rule'].

Files in <output_root>/<SSSS>/:
  stack_statistics.hdf5                     the product (S5 covariance before, C1 covariance after the swap)
  stack_statistics.c1_new.hdf5              the new file between writing and the swap
  stack_statistics.s5_invalid.hdf5          the old file after the swap, kept until independently verified
  stack_statistics.c1_regen_receipt.json    receipt: old/new sha256, fitting_inputs sha256 (recorded and re-hashed),
                                            code and config hashes, checks, per-bin covariance summary, history
Usage (maas, nice 19, through tools/remote_run.sh or guarded_run.py):
  python regen_lau_covariance.py regen  --root <output_root> --snapshot <SS> --config <config.json> [--swap] [--out J]
  python regen_lau_covariance.py swap   --root <output_root> --snapshot <SS>          (after an independent check)
  python regen_lau_covariance.py delete-backup --root <output_root> --snapshot <SS> --verification <verify.json>
'regen' refuses to run if a c1_new or s5_invalid file exists or the old file's sha256 differs from the recorded one.
It writes the new file (.tmp, renamed to .c1_new.hdf5 when complete), verifies it against the old one (every
non-covariance object bitwise equal; covariance datasets whose meaning C1 did not change bitwise equal; the C1 flags
consistent), re-hashes fitting_inputs.hdf5 (must equal radius_comparison.json:fitting_inputs_sha256), and with --swap
renames old -> .s5_invalid.hdf5 and new -> stack_statistics.hdf5. radius_comparison.json is NOT rewritten: its
stacking.stack_statistics.sha256 keeps naming the S5 file; the receipt maps it to the new sha256 and holds the C1 per-bin
summary that a full C1 prepare would have written there.
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import physics as P  # noqa: E402
import postrules as R  # noqa: E402
import prepare_inputs as PI  # noqa: E402
import truncation as T  # noqa: E402

for module in (P, R, PI, T):
    if Path(module.__file__).resolve().parent != HERE:
        raise ImportError(f'{module.__name__} must come from {HERE}')

# BB C1 runner receipt runner_c1_laucov_20261126T094139Z.sha256 (sha256 e0bd2e2e...): the modules used here
C1_RECEIPT = 'runner_c1_laucov_20261126T094139Z.sha256'
EXPECTED = {'postrules.py': 'ca0225b24c07dba60cf73d0041494db69daeda6ada1ab9cfafcfb7b7ae326e8f',
            'physics.py': '2d7a85536a20d0d0a5823f5414e89e659fc7a6835e720b742d8cb6559689a47d',
            'prepare_inputs.py': 'cca427e34be4716ebfccb256c6872749171a951ac0cbc5fa0a6ffd648b810819',
            'truncation.py': '40013ea312ade20e5cff3621c9ce51fa27c65a4c5b05415cf599dcd8d583fb65',
            'radius_references.json': 'b10b6dcf41b8102a6501a21ff05cabf4e90203c483970492a5f90211e5a0ea1f'}
S5_POSTRULES = 'c72ca0ad01f7680162578c48685ee973f42b0a67300522a037417ff663eda8e8'
C1_NEW_OPTION_KEYS = ('noise_cross_term', 'min_haloes_per_dimension', 'psd_floor_relative')
# datasets of a covariance mode group whose meaning BB C1 did not change (C1 RESULTS implementation.unchanged), and the
# covariance-group datasets/attributes outside the modes: bitwise equal in the old and new file when the inputs agree
UNCHANGED_MODE = ('C', 'corr', 'sigma', 'C_jk_se', 'corr_jk_se', 'sigma_jk_se', 'noise_diag', 'noise_share',
                  'sigma_intrinsic', 'sigma_intrinsic_jk_se', 'n_negative_intrinsic_variance', 'trend_at_node',
                  'slope_at_node')
CHANGED_MODE = ('C_intrinsic', 'corr_intrinsic', 'C_intrinsic_jk_se', 'corr_intrinsic_jk_se')
NEW_MODE = ('C_intrinsic_raw', 'C_intrinsic_raw_jk_se', 'corr_intrinsic_raw', 'noise_cross', 'noise_cross_share',
            'covariance_determined', 'min_haloes_required', 'eigenvalues_raw', 'eigenvalues',
            'n_negative_eigenvalues_raw', 'psd_repaired', 'psd_n_clipped', 'psd_clipped_fraction',
            'psd_relative_change', 'psd_floor')
CHANGED_ATTRS = ('noise_correction',)
NAMES = dict(product='stack_statistics.hdf5', new='stack_statistics.c1_new.hdf5', tmp='stack_statistics.c1_new.tmp',
             backup='stack_statistics.s5_invalid.hdf5', receipt='stack_statistics.c1_regen_receipt.json')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(2**22), b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(PI.json_safe(value), indent=1, allow_nan=False, default=str) + '\n')
    tmp.replace(path)


def guard():
    """Memory floor and host/nice rule of pipeline.guard (not imported: pipeline pulls in the extraction stack)."""
    import psutil
    if psutil.virtual_memory().available/2**30 < 5:
        raise RuntimeError('Available memory < 5 GiB')
    host = socket.gethostname().lower()
    if not any(name in host for name in ['maas', 'idark', 'luhpc', 'strw']):
        raise RuntimeError('Runs on maas/idark/luhpc, not the laptop')
    if 'maas' in host and os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise RuntimeError('maas work runs at nice 19')


def code_hashes():
    got = {name: sha(HERE/name) for name in EXPECTED}
    bad = {k: v for k, v in got.items() if v != EXPECTED[k]}
    if bad:
        raise RuntimeError(f'Module hashes differ from the C1 receipt {C1_RECEIPT}: {bad}')
    got['regen_lau_covariance.py'] = sha(Path(__file__))
    return got


# ------------------------------------------------------------------------------------------------ bitwise comparison
def _value_bytes(v):
    if isinstance(v, (bytes, str)):
        return type(v).__name__, v if isinstance(v, bytes) else v.encode()
    a = np.asarray(v)
    return f'{a.dtype.str}{a.shape}', a.tobytes()


def attrs_equal(a, b, skip=()):
    ka, kb = set(a.keys()) - set(skip), set(b.keys()) - set(skip)
    if ka != kb:
        return False, f'attribute keys differ: {sorted(ka ^ kb)}'
    diff = [k for k in sorted(ka) if _value_bytes(a[k]) != _value_bytes(b[k])]
    return (not diff), (f'attributes differ: {diff}' if diff else '')


def dataset_equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return np.asarray(a[()]).tobytes() == np.asarray(b[()]).tobytes()


def walk(group, prefix=''):
    """Every object path below group (manual recursion; the files are small)."""
    out = {}
    for key in group.keys():
        obj = group[key]
        path = f'{prefix}{key}'
        out[path] = obj
        if isinstance(obj, h5py.Group):
            out.update(walk(obj, path + '/'))
    return out


def is_covariance(path):
    parts = path.split('/')
    return len(parts) >= 3 and parts[0] == 'bins' and parts[2] == 'covariance'


def compare_files(old_path, new_path):
    """Checks of the new file against the old one. Returns dict(passed, problems, counts, changed)."""
    problems, n_ds, n_grp, cov = [], 0, 0, dict(unchanged_equal=0, changed_differ=0, changed_equal=[], new_present=0)
    with h5py.File(old_path, 'r') as fo, h5py.File(new_path, 'r') as fn:
        ok, msg = attrs_equal(fo.attrs, fn.attrs, skip=('covariance_options', 'covariance_code_sha256_postrules',
                                                        'covariance_regeneration'))
        if not ok:
            problems.append(f'root {msg}')
        extra = set(fn.attrs) - set(fo.attrs) - {'covariance_code_sha256_postrules', 'covariance_regeneration'}
        if extra:
            problems.append(f'unexpected new root attributes {sorted(extra)}')
        po, pn = walk(fo), walk(fn)
        non_o = {p for p in po if not is_covariance(p)}
        non_n = {p for p in pn if not is_covariance(p)}
        if non_o != non_n:
            problems.append(f'non-covariance objects differ: {sorted(non_o ^ non_n)[:10]}')
        for p in sorted(non_o & non_n):
            a, b = po[p], pn[p]
            if type(a) is not type(b):
                problems.append(f'{p}: object type differs')
                continue
            ok, msg = attrs_equal(a.attrs, b.attrs)
            if not ok:
                problems.append(f'{p}: {msg}')
            if isinstance(a, h5py.Dataset):
                n_ds += 1
                if not dataset_equal(a, b):
                    problems.append(f'{p}: dataset bytes differ')
            else:
                n_grp += 1
        # covariance groups
        labels = list(fo['bins'].keys())
        for lab in labels:
            go, gn = fo[f'bins/{lab}'], fn[f'bins/{lab}']
            if ('covariance' in go) != ('covariance' in gn):
                problems.append(f'{lab}: covariance group presence differs')
                continue
            if 'covariance' not in go:
                continue
            co_, cn = go['covariance'], gn['covariance']
            ok, msg = attrs_equal(co_.attrs, cn.attrs, skip=CHANGED_ATTRS)
            if not ok:
                problems.append(f'{lab}/covariance: {msg}')
            if not str(cn.attrs['noise_correction']).startswith('applied (BB C1'):
                problems.append(f'{lab}/covariance: noise_correction is not the C1 statement')
            for key in co_.keys():
                if key in ('kllr', 'bin_mean'):
                    continue
                if key not in cn or not dataset_equal(co_[key], cn[key]):
                    problems.append(f'{lab}/covariance/{key}: differs')
                else:
                    cov['unchanged_equal'] += 1
            if set(cn.keys()) != set(co_.keys()):
                problems.append(f'{lab}/covariance: member set differs {sorted(set(cn.keys()) ^ set(co_.keys()))}')
            for mode in [m for m in ('kllr', 'bin_mean') if m in co_]:
                mo, mn = co_[mode], cn[mode]
                ok, msg = attrs_equal(mo.attrs, mn.attrs)
                if not ok:
                    problems.append(f'{lab}/{mode}: {msg}')
                expected = set(mo.keys()) | set(NEW_MODE)
                if set(mn.keys()) != expected:
                    problems.append(f'{lab}/{mode}: members {sorted(set(mn.keys()) ^ expected)} unexpected/missing')
                for key in mo.keys():
                    if key not in mn:
                        continue
                    same = dataset_equal(mo[key], mn[key])
                    if key in UNCHANGED_MODE:
                        if same:
                            cov['unchanged_equal'] += 1
                        else:
                            problems.append(f'{lab}/{mode}/{key}: changed although C1 keeps its meaning')
                    elif key in CHANGED_MODE:
                        if same:
                            cov['changed_equal'].append(f'{lab}/{mode}/{key}')
                        else:
                            cov['changed_differ'] += 1
                    else:
                        problems.append(f'{lab}/{mode}/{key}: unknown old dataset')
                cov['new_present'] += sum(1 for k in NEW_MODE if k in mn)
                problems += [f'{lab}/{mode}: {m}' for m in mode_validity(mn, cn)]
    return dict(passed=not problems, problems=problems, n_datasets_compared=n_ds, n_groups_compared=n_grp,
                covariance=cov)


def mode_validity(m, cov_group):
    """C1 contract of one stored mode group (lau_covariance docstring)."""
    out = []
    C = m['C'][()]
    dim = len(C)
    nd = m['noise_diag'][()]
    ns = dim//2
    Nm = np.diag(nd)
    nc = m['noise_cross'][()]
    if len(nc) != ns:
        out.append('noise_cross length != number of shells')
    for k in range(len(nc)):
        Nm[k, ns+k] = Nm[ns+k, k] = nc[k]
    raw = m['C_intrinsic_raw'][()]
    if np.asarray(C - Nm).tobytes() != raw.tobytes():
        out.append('C_intrinsic_raw != C - noise matrix (bitwise)')
    det = bool(m['covariance_determined'][()])
    need = float(m['min_haloes_required'][()])
    n_eff = float(cov_group.attrs['n_eff'])
    if need != 3.0*dim or det != (n_eff >= need):
        out.append(f'covariance_determined {det} inconsistent with N_eff {n_eff} and {need} required')
    Ci, corr = m['C_intrinsic'][()], m['corr_intrinsic'][()]
    off = ~np.eye(dim, dtype=bool)
    if det:
        lam = np.linalg.eigvalsh(0.5*(Ci + Ci.T))
        if not (np.all(np.isfinite(Ci)) and np.array_equal(Ci, Ci.T) and lam.min() > 0):
            out.append(f'determined C_intrinsic not symmetric positive definite (min eigenvalue {lam.min():.3g})')
        if not (np.all(np.isfinite(corr)) and np.max(np.abs(corr[off])) <= 1 and np.all(np.diag(corr) == 1)):
            out.append('determined corr_intrinsic not finite with |corr| <= 1 and unit diagonal')
    else:
        if not (np.all(np.isnan(Ci[off])) and np.all(np.isnan(corr[off]))):
            out.append('undetermined C_intrinsic/corr_intrinsic not NaN off the diagonal')
        if bool(m['psd_repaired'][()]):
            out.append('undetermined matrix flagged psd_repaired')
    return out


# ------------------------------------------------------------------------------------------------ regeneration
def regen(args):
    t0 = time.time()
    guard()
    code = code_hashes()
    root = Path(args.root)/f'{int(args.snapshot):04d}'
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text())
    if cfg.get('schema_version') != 5 or Path(cfg['output_root']) != Path(args.root):
        raise ValueError('config is not the schema-5 config of this output root')
    paths = {k: root/v for k, v in NAMES.items()}
    for k in ('new', 'tmp', 'backup'):
        if paths[k].exists():
            raise FileExistsError(f'{paths[k]} exists: an earlier regeneration is pending; resolve it first')
    if paths['receipt'].exists():
        raise FileExistsError(f'{paths["receipt"]} exists: this output was already regenerated')
    rc = json.loads((root/'radius_comparison.json').read_text())
    st, co = R.stacking_options(cfg), R.covariance_options(cfg)
    rec_st = rc['stacking']['stack_statistics']
    checks, notes = {}, []
    # ---- the old product is the recorded S5 file, and cfg is the configuration that made it
    old_sha = sha(paths['product'])
    checks['old_sha256_equals_radius_comparison'] = old_sha == rec_st['sha256']
    co_s5 = {k: v for k, v in co.items() if k not in C1_NEW_OPTION_KEYS}
    with h5py.File(paths['product'], 'r') as fo:
        checks['old_written_by_s5_postrules'] = fo.attrs['code_sha256_postrules'] == S5_POSTRULES
        checks['config_covariance_options_match_old'] = json.loads(fo.attrs['covariance_options']) == co_s5
        checks['config_stacking_options_match_old'] = json.loads(fo.attrs['stacking_options']) == st
        bins = [(lab, float(fo[f'bins/{lab}'].attrs['log_mass_low']), float(fo[f'bins/{lab}'].attrs['log_mass_high']),
                 int(fo[f'bins/{lab}'].attrs['n_haloes'])) for lab in fo['bins']]
        old_halo_index = {lab: fo[f'bins/{lab}/halo_index'][()] for lab, *_ in bins if f'bins/{lab}/halo_index' in fo}
    checks['config_matches_radius_comparison'] = (rc['stacking']['scatter_covariance'] == co_s5
                                                  and rc['stacking']['options'] == st
                                                  and rc['inner_edge_rule'] == cfg['inner_edge_rule'])
    order = [(b['label'], b['log_mass_low'], b['log_mass_high'], b['n_haloes']) for b in rec_st['bins']]
    checks['bins_match_radius_comparison'] = sorted(order) == sorted(bins)
    bins = order                                                                    # stack_products order
    ref = T.references(cfg)
    cuts = ref['global_fixed']
    checks['cuts_match_radius_comparison'] = rc['radius_references']['global_fixed'] == cuts
    if not all(checks.values()):
        raise RuntimeError(f'pre-checks failed: {checks}')
    ie = {**dict(max_empty_fraction=0.16, empty_below_particles=0.5, kmin=1),
          **{k: v for k, v in cfg['inner_edge_rule'].items() if k != 'rule'}}
    fi_path = root/'fitting_inputs.hdf5'
    fi_stat0 = os.stat(fi_path)
    summary, per_bin = [], {}
    tmp = paths['tmp']
    with h5py.File(fi_path, 'r') as basis, h5py.File(paths['product'], 'r') as fo, h5py.File(tmp, 'w') as out:
        if basis.attrs['preparation_code_sha256'] != EXPECTED['prepare_inputs.py'] or 'noise_var' not in basis:
            raise RuntimeError('fitting_inputs.hdf5 was not prepared by the schema-5 prepare_inputs')
        fine, coarse = basis['edges'][:], basis['fit_edges'][:]
        if not (np.array_equal(fine, fo['storage_edges'][()]) and np.array_equal(coarse, fo['fit_edges'][()])):
            raise RuntimeError('edges of fitting_inputs and stack_statistics differ')
        logm = np.log10(basis['haloes/m200c'][:])
        block = basis['haloes/block'][:]
        if not np.all(basis['haloes/weight'][:] == 1):
            raise ValueError('Stack products are defined on unit catalogue weights')
        halo_index = basis['haloes/halo_index'][:]
        rows = {lab: np.flatnonzero((logm >= lo-1e-10) & (logm < hi-1e-10)) for lab, lo, hi, _ in bins}
        for lab, lo, hi, n in bins:
            if len(rows[lab]) != n or (n and not np.array_equal(halo_index[rows[lab]], old_halo_index[lab])):
                raise RuntimeError(f'{lab}: membership differs from the stored halo_index')
        union = np.unique(np.concatenate([r for r in rows.values()] + [np.zeros(0, np.int64)])).astype(np.int64)
        # one pass per dataset over the union of the bin rows (prepare_inputs.read_rows: identical values)
        names = ['P/a2ii', 'E/a2ii', 'counts/a2ii'] + [f'noise_var/{f}/a2ii' for f in co['fields']]
        data = {}
        for name in names:
            guard()
            data[name] = PI.read_rows(basis[name], union)
            print(f'{utc()} read {name} {data[name].shape}', flush=True)
        # ---- copy everything except the covariance groups (H5Ocopy: same bytes and attributes)
        for k, v in fo.attrs.items():
            out.attrs[k] = v
        out.attrs['covariance_options'] = json.dumps(co)
        out.attrs['covariance_code_sha256_postrules'] = code['postrules.py']
        out.attrs['covariance_regeneration'] = json.dumps(dict(
            entry_point='fullsnap_production_v2/regen_lau_covariance.py', entry_point_sha256=code['regen_lau_covariance.py'],
            utc=utc(), replaces_sha256=old_sha, c1_runner_receipt=C1_RECEIPT,
            note='bins/*/covariance recomputed with the BB C1 postrules from fitting_inputs.hdf5 (read-only); every other '
                 'object copied unchanged from the S5 file (BB RG2_cov_regen)'))
        for key in fo.keys():
            if key != 'bins':
                fo.copy(fo[key], out, name=key)
        gb = out.create_group('bins')
        for k, v in fo['bins'].attrs.items():
            gb.attrs[k] = v
        for lab, lo, hi, n in bins:
            gi = fo[f'bins/{lab}']
            g = gb.create_group(lab)
            for k, v in gi.attrs.items():
                g.attrs[k] = v
            for key in gi.keys():
                if key != 'covariance':
                    fo.copy(gi[key], g, name=key)
            rec = dict(label=lab, log_mass_low=lo, log_mass_high=hi, n_haloes=int(n))
            summary.append(rec)
            if not n or not co['enabled']:
                continue
            guard()
            t1 = time.time()
            pos = np.searchsorted(union, rows[lab])
            prof = {f: data[f'{f}/a2ii'][pos] for f in ('P', 'E')}
            # ---------------- covariance block of prepare_inputs.stack_products (C1 runner), same statements
            counts = data['counts/a2ii'][pos]
            c35 = P.rebin_density(counts/P.volume(fine), fine, coarse)*P.volume(coarse)
            S, sinfo = R.covariance_shells(co, counts, fine, coarse, cuts, ie)
            w = np.ones(len(rows[lab])) if co['weights'] == 'unit' else R.bin_weights(st, logm[rows[lab]], lo, hi)
            prof35 = {f: P.rebin_density(prof[f], fine, coarse) for f in co['fields']}
            nv35 = ({f: R.rebin_noise_var(data[f'noise_var/{f}/a2ii'][pos], fine, coarse) for f in co['fields']}
                    if 'noise_var' in basis else None)
            cov = R.lau_covariance(logm[rows[lab]], prof35, c35, block[rows[lab]], S, co, w, noise_var=nv35)
            h = g.create_group('covariance')
            h.attrs['shell_rule'] = json.dumps(sinfo)
            h.attrs['fields'] = json.dumps(cov['fields'])
            h.attrs['status'] = cov['status']
            h.attrs['noise_correction'] = cov['noise_correction']
            h['shells'] = np.asarray(cov['shells'], int)
            h['shell_edges'] = coarse[np.r_[cov['shells'], cov['shells'][-1]+1]] if cov['shells'] else np.zeros(0)
            crec = dict(status=cov['status'], shell_rule=sinfo, n_used=cov.get('n_used'),
                        n_excluded_nonpositive=cov.get('n_excluded_nonpositive'),
                        excluded_fraction=PI._finite(cov['excluded_fraction']) if 'excluded_fraction' in cov else None,
                        shells_R200c=[float(coarse[cov['shells'][0]]), float(coarse[cov['shells'][-1]+1])] if cov['shells'] else None)
            for key in ('n_all', 'n_used', 'n_excluded_nonpositive', 'n_eff', 'node_log10_M200c', 'excluded_fraction'):
                if key in cov:
                    h.attrs[key] = cov[key]
            for key in ('zero_fraction',):
                for f, arr in cov.get(key, {}).items():
                    h[f'{key}_{f}'] = np.asarray(arr)
            for key in ('poisson_var_equal_weight', 'count_median', 'noise_rel_var_mean', 'noise_effective_particles_median'):
                if key in cov:
                    h[key] = np.asarray(cov[key])
            crec['noise_correction'] = cov['noise_correction']
            if cov['status'] == 'ok':
                ns = len(cov['shells'])
                for mode in co['mass_trend']:
                    item = cov[mode]
                    hm = h.create_group(mode)
                    hm.attrs['n_blocks'] = item['n_blocks']
                    for key, arr in item.items():
                        if key != 'n_blocks':
                            hm[key] = np.asarray(arr)
                    sig = np.asarray(item['sigma'])
                    corr = np.asarray(item['corr'])
                    crec[mode] = {f'sigma_ln{f}': PI._range(sig[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])}
                    if len(cov['fields']) == 2:
                        crec[mode]['corr_same_shell_PE'] = PI._range([corr[i, ns+i] for i in range(ns)])
                    if 'C_intrinsic' in item:
                        si, sh = np.asarray(item['sigma_intrinsic']), np.asarray(item['noise_share'])
                        crec[mode].update({f'sigma_intrinsic_ln{f}': PI._range(si[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])})
                        crec[mode].update({f'noise_share_ln{f}': PI._range(sh[i*ns:(i+1)*ns]) for i, f in enumerate(cov['fields'])})
                        crec[mode]['n_negative_intrinsic_variance'] = item['n_negative_intrinsic_variance']
                first = cov[co['mass_trend'][0]]['sigma'][:ns]
                crec['shot_noise_share_first_field_max'] = PI._finite(np.max(np.asarray(cov['poisson_var_equal_weight'])
                                                                             / np.asarray(first)**2))
            rec['covariance'] = crec
            # ---------------- end of the stack_products statements
            flags = dict(status=cov['status'], n_used=cov.get('n_used'), n_eff=cov.get('n_eff'),
                         dim=len(cov['fields'])*len(cov['shells']), seconds=round(time.time()-t1, 2))
            if cov['status'] == 'ok':
                for mode in co['mass_trend']:
                    item = cov[mode]
                    flags[mode] = {k: item.get(k) for k in ('covariance_determined', 'min_haloes_required', 'psd_repaired',
                                                            'psd_n_clipped', 'psd_clipped_fraction',
                                                            'psd_relative_change', 'n_negative_eigenvalues_raw')}
            per_bin[lab] = flags
            print(f'{utc()} {lab}: {json.dumps(PI.json_safe(flags))}', flush=True)
    fi_stat1 = os.stat(fi_path)
    tmp.replace(paths['new'])
    new_sha = sha(paths['new'])
    comparison = compare_files(paths['product'], paths['new'])
    print(f'{utc()} comparison passed={comparison["passed"]} problems={comparison["problems"][:5]}', flush=True)
    fi_sha = sha(fi_path)
    checks.update(comparison_passed=comparison['passed'],
                  fitting_inputs_unchanged=(fi_sha == rc['fitting_inputs_sha256']
                                            and (fi_stat0.st_size, fi_stat0.st_mtime_ns) == (fi_stat1.st_size, fi_stat1.st_mtime_ns)),
                  old_unchanged_during_run=sha(paths['product']) == old_sha)
    receipt = dict(
        tid='RG2_cov_regen', state='NEW_WRITTEN', host=socket.gethostname(), start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(t0)),
        snapshot=f'{int(args.snapshot):04d}', redshift=rc['redshift'], root=str(root),
        code=dict(dir=str(HERE), sha256=code, c1_runner_receipt=C1_RECEIPT),
        config=dict(path=str(cfg_path), sha256=sha(cfg_path)),
        covariance_options=co,
        fitting_inputs=dict(path=str(fi_path), opened='r (h5py read-only)', sha256_recorded=rc['fitting_inputs_sha256'],
                            sha256_after=fi_sha, size=fi_stat1.st_size, mtime_ns_before=fi_stat0.st_mtime_ns,
                            mtime_ns_after=fi_stat1.st_mtime_ns),
        old=dict(name=NAMES['product'], sha256=old_sha, size=os.stat(paths['product']).st_size,
                 sha256_recorded_in_radius_comparison=rec_st['sha256'], code_sha256_postrules=S5_POSTRULES),
        new=dict(name=NAMES['new'], sha256=new_sha, size=os.stat(paths['new']).st_size),
        checks=checks, comparison=comparison, per_bin_flags=per_bin,
        radius_comparison_summary_c1=summary,
        radius_comparison_note='radius_comparison.json is not rewritten: stacking.stack_statistics.sha256 there names the S5 '
                               'file; radius_comparison_summary_c1 is the per-bin summary a full C1 prepare would write',
        history=[dict(utc=utc(), event='new file written and compared', seconds=round(time.time()-t0, 1))])
    passed = all(checks.values())
    receipt['passed_before_swap'] = passed
    if args.out:
        write_json(args.out, receipt)
    if not passed:
        receipt['state'] = 'FAILED_CHECKS'
        write_json(paths['receipt'].with_name(NAMES['receipt'] + '.failed'), receipt)
        raise RuntimeError(f'checks failed, nothing swapped: {checks}; problems {comparison["problems"][:10]}')
    write_json(paths['receipt'], receipt)
    if args.swap:
        do_swap(root, receipt)
    if args.out:
        write_json(args.out, json.loads(paths['receipt'].read_text()))
    print(json.dumps(dict(snapshot=receipt['snapshot'], state=json.loads(paths['receipt'].read_text())['state'],
                          old=old_sha, new=new_sha, seconds=round(time.time()-t0, 1))), flush=True)


def do_swap(root, receipt):
    paths = {k: root/v for k, v in NAMES.items()}
    if receipt['state'] != 'NEW_WRITTEN' or not receipt['passed_before_swap']:
        raise RuntimeError('only a verified NEW_WRITTEN regeneration can be swapped')
    if paths['backup'].exists():
        raise FileExistsError(paths['backup'])
    if sha(paths['product']) != receipt['old']['sha256'] or sha(paths['new']) != receipt['new']['sha256']:
        raise RuntimeError('old or new file changed since the regeneration')
    os.rename(paths['product'], paths['backup'])
    os.rename(paths['new'], paths['product'])
    final = sha(paths['product'])
    if final != receipt['new']['sha256'] or sha(paths['backup']) != receipt['old']['sha256']:
        raise RuntimeError('hash after the swap differs')
    receipt['state'] = 'SWAPPED'
    receipt['old']['name'] = NAMES['backup']
    receipt['new']['name'] = NAMES['product']
    receipt['history'].append(dict(utc=utc(), event=f'swapped: {NAMES["product"]} -> {NAMES["backup"]}, '
                                                    f'{NAMES["new"]} -> {NAMES["product"]}; hashes re-checked'))
    write_json(paths['receipt'], receipt)


def swap(args):
    guard()
    root = Path(args.root)/f'{int(args.snapshot):04d}'
    receipt = json.loads((root/NAMES['receipt']).read_text())
    do_swap(root, receipt)
    print(json.dumps(dict(snapshot=receipt['snapshot'], state='SWAPPED', new=receipt['new']['sha256'])))


def delete_backup(args):
    guard()
    root = Path(args.root)/f'{int(args.snapshot):04d}'
    paths = {k: root/v for k, v in NAMES.items()}
    receipt = json.loads(paths['receipt'].read_text())
    ver = json.loads(Path(args.verification).read_text())
    snap = receipt['snapshot']
    if receipt['state'] != 'SWAPPED':
        raise RuntimeError('backup is deleted only after the swap')
    if not (ver.get('passed') and ver.get('snapshot') == snap and ver.get('new_sha256') == receipt['new']['sha256']
            and ver.get('old_sha256') == receipt['old']['sha256']):
        raise RuntimeError('the independent verification does not pass for these files')
    product_sha, backup_sha = sha(paths['product']), sha(paths['backup'])
    if product_sha != receipt['new']['sha256'] or backup_sha != receipt['old']['sha256']:
        raise RuntimeError('files changed since the swap')
    size = os.stat(paths['backup']).st_size
    os.remove(paths['backup'])
    receipt['state'] = 'BACKUP_DELETED'
    receipt['backup_deletion'] = dict(utc=utc(), path=str(paths['backup']), sha256=backup_sha, size=size,
                                      verification=str(Path(args.verification).resolve()),
                                      verification_sha256=sha(args.verification), product_sha256_at_deletion=product_sha,
                                      exists_after=paths['backup'].exists())
    receipt['history'].append(dict(utc=utc(), event=f'deleted {NAMES["backup"]} ({size} bytes, sha256 {backup_sha}) after the '
                                                    'independent verification'))
    write_json(paths['receipt'], receipt)
    print(json.dumps(dict(snapshot=snap, state='BACKUP_DELETED', deleted=str(paths['backup']), size=size)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('regen')
    a.add_argument('--root', required=True)
    a.add_argument('--snapshot', required=True)
    a.add_argument('--config', required=True)
    a.add_argument('--swap', action='store_true')
    a.add_argument('--out', default=None, help='copy of the receipt (e.g. in the test folder)')
    b = sub.add_parser('swap')
    b.add_argument('--root', required=True)
    b.add_argument('--snapshot', required=True)
    c = sub.add_parser('delete-backup')
    c.add_argument('--root', required=True)
    c.add_argument('--snapshot', required=True)
    c.add_argument('--verification', required=True)
    args = ap.parse_args()
    dict(regen=regen, swap=swap, **{'delete-backup': delete_backup})[args.cmd](args)


if __name__ == '__main__':
    main()
