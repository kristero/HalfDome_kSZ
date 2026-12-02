"""Stage 1 local side (production venv, plan host): runner config, mirror setup, dry-run gate, per-chunk verification and
replica deletion with receipts. Imports the deployed runner (plan runner_dir) read-only; never edits it.

VR1 (BB VR1_fgas8_leukermeer_route, 2026-12-02) generalisation of the ST1 copy: `config` also sets the runner `run` to the
plan run; `setup` follows the per-output source policy (particles: hypernova symlinks in a flat snapshot folder, or the COSMA
v2 top + chunk-0 stub with swift_snapshot_SSSS a symlink to the node-local replica directory; SOAP: hypernova symlink or the
verified COSMA download; membership: the verified COSMA downloads, or for gates a symlink to another staged folder);
`verify` checks the replica receipt only for COSMA-particle outputs; `delete` refuses hypernova chunks; new mode
    python s1_local.py inputs-delete --plan P --snap S   membership (and COSMA SOAP if plan delete_after_tail lists it)
                                                         deleted with receipts after receipts/complete_SSSS.json (or, in a
                                                         gate plan, on request)
`partials` also removes unfinished membership/SOAP downloads.

    python s1_local.py config   --plan P            stage-1 runner config = the launch config with data_root -> mirror,
                                                    scratch_root -> maas /tmp, snapshots -> stage-1 outputs, exact header
                                                    redshifts; receipt receipts/config.json (every changed key)
    python s1_local.py setup    --plan P --snap S   mirror layout of output S (needs s1_cosma.py setup): v2 top (COSMA top
                                                    with ONLY PartType0/XrayLuminosities 'auxiliary file' removed: X-ray
                                                    option (a), chunk-file values as stage 0), chunk-0 stub, SOAP-HBT and
                                                    64 membership symlinks to maas; per-file gas counts (stub cell tables)
                                                    == maas membership lengths; receipt receipts/setup/SSSS.json
    python s1_local.py gate     --plan P --snap S --file F   (dry run) gate haloes + streamed row ranges -> state/SSSS/gate.json
    python s1_local.py verify   --plan P --snap S --file F   receipts/verify/SSSS_FFF.json (passed true/false; exit 0/1)
    python s1_local.py delete   --plan P --snap S --file F   replica F deleted (F = 0: replaced by the stub) after a passed
                                                    verification; receipts/deletion/SSSS_FFF.json
    python s1_local.py partials --plan P            deletes unfinished replicas (*.partial) with receipts (no build running)

Content gate (AW hbt_cosma hc_content.py, the runner's own SOAP aperture rule of pipeline.merge applied per file):
  single-file halo of file f: every cell of its csr list (catalogue.npz csr_cells/csr_ptr/csr_halo; cells touched by
  its storage_edges[-1] R200c sphere + 0.1 cell pad) is stored in chunk file f (chunk-0 Cells/Files/PartType0);
  end = searchsorted(storage_edges, 1.0); Y_meas(h) = sums[k, :, :, 0, 3, :end].sum() (y_Mpc2, both A2-ii sides, all
  binding classes, phase not_recent_AGN) of checkpoint row k with rows[k] = h; dY = Y_meas / Y200_noagn - 1 (SOAP-HBT
  SO/200_crit/ComptonYWithoutRecentAGNHeating, haloes with Y200_noagn > 0); dN = count(<R200c, quantity 0, all phases)
  - Ngas200 is reported only. Pass: n_eval >= content_min_eval and median|dY| < 1e-3 and p99|dY| < 0.05.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402

MEDIAN_LIMIT, P99_LIMIT = 1e-3, 0.05
_RUNNER = {}


def runner(plan):
    if 'PL' not in _RUNNER:
        sys.path.insert(0, str(plan.runner))
        import pipeline as PL   # noqa: E402
        import gas_grid as GG   # noqa: E402
        _RUNNER.update(PL=PL, GG=GG)
    return _RUNNER['PL'], _RUNNER['GG']


# ---------------------------------------------------------------------- config
def make_config(plan):
    launch = json.loads(Path(plan['launch_config']).read_text())
    cfg = json.loads(json.dumps(launch))
    cfg['data_root'] = str(plan.mirror)
    cfg['run'] = plan.run                       # VR1: the plan run (mirror layout <data_root>/<run>/...)
    cfg['output_root'] = plan['output_root']
    cfg['scratch_root'] = plan['scratch_root']
    cfg['snapshots'] = list(plan.outputs)
    old_z = dict(cfg.get('pilot_redshifts', {}))
    for s in plan.outputs:
        cs = S.read_json(plan.out_state(s)/'cosma_setup.json')
        if not cs or 'header' not in cs:
            raise RuntimeError(f'run s1_cosma.py setup for {s} first (exact header redshift needed)')
        ez = (plan.get('expected_redshift') or {}).get(str(s))     # VR1c (c): header z must match the plan
        if ez is not None and abs(cs['header']['redshift'] - ez) > 1e-3:
            raise RuntimeError(f"{s}: header z {cs['header']['redshift']} != expected {ez}")
        cfg.setdefault('pilot_redshifts', {})[str(s)] = cs['header']['redshift']
    notes = cfg.setdefault('snapshot_input_notes', {})
    for s in plan.outputs:
        pol = plan.policy(s)
        if pol['particles'] == 'cosma':
            src = (f'gas streamed from COSMA {plan["cosma_run"]} one chunk at a time; gas-only replicas in '
                   f'{plan.replica_dir(s)} are deleted after extraction, grid and verification (receipts in '
                   f'{plan.receipts}/deletion); X-ray source: {plan["xray_source"]}')
        else:
            src = f'particles read from {plan.hyper_snapdir(s)} (symlinks, read-only)'
        notes[str(s)] = (f'BB VR1 route ({plan.run}): {src}; SOAP-HBT from {pol["soap"]}; HBT membership whole-file '
                         f'downloads from COSMA {plan.cosma_memberdir(s)} (receipts/membership), deleted after the tail.')
    cfg.setdefault('_comments', []).append('VR1 route config written by s1_local.py config from the launch config; '
                                           'only data_root, run, output_root, scratch_root, snapshots, pilot_redshifts and '
                                           'snapshot_input_notes differ (receipt receipts/config.json).')
    out = plan.runner_config
    S.write_json(out, cfg)
    PL, _ = runner(plan)
    PL.load_config(out)            # the runner's own validation
    changed = sorted(k for k in set(cfg) | set(launch) if json.dumps(cfg.get(k), sort_keys=True)
                     != json.dumps(launch.get(k), sort_keys=True))
    rec = dict(utc=S.utc(), launch_config=plan['launch_config'], launch_sha256=S.sha256_file(plan['launch_config']),
               stage1_config=str(out), stage1_sha256=S.sha256_file(out), changed_keys=changed,
               identity_keys_changed=[k for k in changed if k in ('schema_version', 'data_root', 'run', 'log_mass_min',
                                       'paint_mass_min_Msun', 'seed', 'storage_edges', 'hsml_edges', 'agn_selection',
                                       'xray', 'noise_sums')],
               pilot_redshifts_before={str(s): old_z.get(str(s)) for s in plan.outputs},
               pilot_redshifts_after={str(s): cfg['pilot_redshifts'][str(s)] for s in plan.outputs},
               runner_dir=str(plan.runner), runner_receipt=plan.get('runner_receipt'))
    S.write_json(plan.receipts/'config.json', rec)
    print(json.dumps(dict(changed=changed, config=str(out))))


# ---------------------------------------------------------------------- setup
def setup(plan, snap):
    import h5py
    cs = S.read_json(plan.out_state(snap)/'cosma_setup.json')
    pol = plan.policy(snap)
    if not cs or not cs.get('setup_complete'):
        raise RuntimeError('run s1_cosma.py setup first')
    rec = dict(snapshot=snap, utc_start=S.utc(), xray_source=plan['xray_source'], policy=pol)
    if pol['particles'] == 'hypernova':        # VR1: flat snapshot folder of symlinks to the hypernova top and chunks
        return setup_finish(plan, snap, cs, pol, rec, setup_hypernova_particles(plan, snap, cs, rec))
    orig, stub = plan.cosma_top_original(snap), plan.stub(snap)
    if S.sha256_file(orig) != cs['top']['sha256'] or S.sha256_file(stub) != cs['chunk0_stub']['sha256']:
        raise RuntimeError('COSMA top or stub changed since s1_cosma.py setup')
    top = plan.top(snap)
    top.parent.mkdir(parents=True, exist_ok=True)
    old = S.read_json(plan.setup_receipt(snap), {}) or {}
    if not (top.exists() and old.get('top_v2', {}).get('sha256') == S.sha256_file(top)):
        if plan['xray_source'] != 'chunk_values':
            raise RuntimeError('only X-ray option (a) chunk_values is implemented (option (b) needs a runner change)')
        tmp = top.with_name(top.name + '.tmp')
        shutil.copyfile(orig, tmp)
        with h5py.File(tmp, 'a') as f:
            aux = sorted(n for n in f['PartType0'] if 'auxiliary file' in f['PartType0'][n].attrs)
            bad = [n for n in aux if n in S.V2_FIELDS and n != 'XrayLuminosities']
            if bad:
                raise RuntimeError(f'auxiliary links on v2 fields {bad}: not covered by option (a)')
            removed = []
            if 'XrayLuminosities' in aux:
                removed.append(dict(dataset='PartType0/XrayLuminosities', attribute='auxiliary file',
                                    value=S._default(f['PartType0/XrayLuminosities'].attrs['auxiliary file'])))
                del f['PartType0/XrayLuminosities'].attrs['auxiliary file']
            if 'Parameters' not in f or 'PartType0' not in f:
                raise RuntimeError('top lacks Parameters or PartType0 (silent softening fallback / disabled guard, G1c C3)')
        tmp.replace(top)
        rec['top_v2'] = dict(path=str(top), sha256=S.sha256_file(top), source=str(orig), source_sha256=cs['top']['sha256'],
                             auxiliary_links_in_source=aux, removed=removed,
                             note='X-ray option (a): chunk-file XrayLuminosities, as v2 reads them on maas for stage 0; '
                                  'nothing else edited (G1 step 6: reader quantities then equal maas)')
    else:
        rec['top_v2'] = old['top_v2']
    c0 = plan.chunk(snap, 0)
    swift = c0.parent                           # VR1: swift_snapshot_SSSS -> node-local replica directory (symlink)
    rdir = plan.replica_dir(snap)
    rdir.mkdir(parents=True, exist_ok=True)
    if not swift.is_symlink():
        if swift.exists():
            raise RuntimeError(f'{swift} exists and is not the replica-directory symlink')
        swift.symlink_to(rdir)
    elif os.readlink(swift) != str(rdir):
        raise RuntimeError(f'{swift} points elsewhere')
    r0 = S.read_json(plan.replica_receipt(snap, 0))
    full0 = r0 is not None and not plan.deletion_receipt(snap, 0).exists()
    if not full0 and not (c0.exists() and S.sha256_file(c0) == cs['chunk0_stub']['sha256']):
        tmp = c0.with_name(c0.name + '.tmp')
        shutil.copyfile(stub, tmp)
        tmp.replace(c0)
    rec['chunk0'] = dict(path=str(c0), state='full replica (build receipt, not yet deleted)' if full0 else 'stub',
                         stub_sha256=cs['chunk0_stub']['sha256'], replica_dir=str(rdir))
    n_files = int(cs['header']['n_files']) if cs['header']['n_files'] > 1 else int(cs['listing']['n_chunk_files'])
    with h5py.File(stub, 'r') as s0:
        files = s0['Cells/Files/PartType0'][...]
        counts = s0['Cells/Counts/PartType0'][...]
        nfps = int(np.asarray(s0['Header'].attrs['NumFilesPerSnapshot']).reshape(-1)[0])
    if nfps != n_files or cs['listing']['n_chunk_files'] != nfps:
        raise RuntimeError(f'chunk files: header {nfps}, listing {cs["listing"]["n_chunk_files"]}')
    per_file = np.bincount(files, weights=counts, minlength=nfps).astype(np.int64)
    return setup_finish(plan, snap, cs, pol, rec, per_file)


def setup_hypernova_particles(plan, snap, cs, rec):
    """VR1: mirror snapshot folder = real directory with symlinks to the hypernova top and its chunk files (links only;
    /net/hypernova is read-only). Returns the per-file gas counts (hypernova chunk-0 cell tables)."""
    import h5py
    sd = plan.snapdir(snap)
    sd.mkdir(parents=True, exist_ok=True)
    if sd.is_symlink():
        raise RuntimeError(f'{sd} must be a real directory')
    with h5py.File(plan.hyper_top(snap), 'r') as f:
        aux = sorted(n for n in f['PartType0'] if 'auxiliary file' in f['PartType0'][n].attrs)
        if 'Parameters' not in f or 'PartType0' not in f:
            raise RuntimeError('hypernova top lacks Parameters or PartType0')
    bad = [n for n in aux if n in S.V2_FIELDS]
    if bad:
        raise RuntimeError(f'hypernova top links v2 fields {bad} to auxiliary files: the runner reads chunk values only')
    per_file = np.asarray(cs['hypernova']['per_file_gas'], dtype=np.int64)
    links = [(plan.top(snap), plan.hyper_top(snap))] + [(plan.chunk(snap, i), plan.hyper_chunk(snap, i))
                                                       for i in range(len(per_file))]
    for link, target in links:
        if not target.is_file():
            raise RuntimeError(f'hypernova file missing: {target}')
        if not link.is_symlink():
            link.symlink_to(target)
        elif os.readlink(link) != str(target):
            raise RuntimeError(f'{link} points elsewhere')
    extra = sorted(p.name for p in sd.iterdir() if not p.is_symlink())
    if extra or (sd/f'swift_snapshot_{snap:04d}').exists():
        raise RuntimeError(f'unexpected entries in {sd}: {extra}')
    rec['particles'] = dict(source='hypernova', snapdir=str(sd), links=len(links), target_dir=str(plan.hyper_snapdir(snap)),
                            top_auxiliary_links=aux, top_bytes=plan.hyper_top(snap).stat().st_size)
    return per_file


def setup_finish(plan, snap, cs, pol, rec, per_file):
    """VR1: SOAP-HBT and membership per policy, per-file count check, SOAP centrals, receipt."""
    import h5py
    soap = plan.soap(snap)
    soap.parent.mkdir(parents=True, exist_ok=True)
    if pol['soap'] == 'hypernova':
        target = plan.hyper_soap(snap)
        if not target.is_file():
            raise RuntimeError(f'SOAP-HBT missing on hypernova: {target}')
        if not soap.is_symlink():
            soap.symlink_to(target)
        elif os.readlink(soap) != str(target):
            raise RuntimeError(f'{soap} points elsewhere')
        rec['soap_source'] = dict(kind='hypernova symlink', target=str(target))
    else:
        sr = S.read_json(plan.soap_receipt(snap)) or {}
        if not (sr.get('verified') and soap.is_file() and not soap.is_symlink() and soap.stat().st_size == sr.get('bytes')):
            raise RuntimeError('COSMA SOAP-HBT not staged/verified: run s1_cosma.py soap first')
        target = soap
        rec['soap_source'] = dict(kind='COSMA whole-file download', path=str(soap), bytes=sr['bytes'], sha256=sr['sha256'])
    md = plan.membdir(snap)
    nfps = len(per_file)
    if pol['membership'] == 'cosma':
        mr = S.read_json(plan.membership_receipt(snap)) or {}
        if not mr.get('all_verified') or int(mr.get('n_files', -1)) != nfps:
            raise RuntimeError('membership not staged/verified: run s1_cosma.py membership first')
        if md.is_symlink():
            raise RuntimeError(f'{md} must be a real directory for COSMA membership')
        for i in range(nfps):
            p, r = md/f'membership_{snap:04d}.{i}.hdf5', mr['files'][str(i)]
            if not p.is_file() or p.stat().st_size != r['bytes'] or int(p.stat().st_mtime) != r['mtime']:
                raise RuntimeError(f'{p} differs from its download receipt (size/mtime)')
        rec['membership_source'] = dict(kind='COSMA whole-file downloads', dir=str(md), receipt=str(plan.membership_receipt(snap)),
                                        total_bytes=mr.get('total_bytes'))
    else:
        tdir = Path(pol['membership'][len('link:'):])
        if not md.is_symlink():
            if md.exists():
                raise RuntimeError(f'{md} exists and is not a symlink (gate link policy)')
            md.symlink_to(tdir)
        elif os.readlink(md) != str(tdir):
            raise RuntimeError(f'{md} points elsewhere')
        rec['membership_source'] = dict(kind='gate link to another staged folder', target=str(tdir))
    rows = []
    for i in range(nfps):
        t = md/f'membership_{snap:04d}.{i}.hdf5'
        with h5py.File(t, 'r') as m:
            n_m = int(m['PartType0/GroupNr_bound'].shape[0])
            dt = str(m['PartType0/GroupNr_bound'].dtype)
        rows.append([i, int(per_file[i]), n_m, dt])
    rec['membership'] = dict(n_files=nfps, columns=['file', 'gas_from_cell_tables', 'membership_rows', 'dtype'],
                             rows=rows, all_equal=all(r[1] == r[2] for r in rows),
                             total_gas=int(per_file.sum()), header_n_gas=cs['header']['n_gas'])
    if not rec['membership']['all_equal'] or int(per_file.sum()) != cs['header']['n_gas']:
        raise RuntimeError('per-file gas counts differ from the membership lengths or the header total')
    # SOAP centrals for the cost model (same selection as pipeline.central_selection: IsCentral, M200c >= floor, R200c > 0)
    with h5py.File(target, 'r') as f:
        def col(name):
            d = f[name]
            fac = float(np.asarray(d.attrs['Conversion factor to physical CGS (including cosmological corrections)']).reshape(-1)[0])
            return np.asarray(d[...], dtype=np.float64)*fac
        m200 = col('SO/200_crit/TotalMass')/1.98841e33
        r200 = col('SO/200_crit/SORadius')
        cen = np.asarray(f['InputHalos/IsCentral'][...]) == 1
    ok = cen & (r200 > 0)
    rec['soap'] = dict(path=str(target), n_rows=int(len(m200)), n_centrals_ge_11p7=int(np.sum(ok & (m200 >= 10**11.7))),
                       n_centrals_ge_12p7=int(np.sum(ok & (m200 >= 10**12.7))),
                       n_centrals_ge_13=int(np.sum(ok & (m200 >= 1e13))), n_centrals_ge_14=int(np.sum(ok & (m200 >= 1e14))))
    rec['header'] = cs['header']
    rec['utc_end'] = S.utc()
    S.write_json(plan.setup_receipt(snap), rec)
    print(json.dumps(dict(snap=snap, z=cs['header']['redshift'], membership_equal=rec['membership']['all_equal'],
                          n_centrals=rec['soap']['n_centrals_ge_11p7'], top_removed=rec.get('top_v2', {}).get('removed'))))


# ---------------------------------------------------------------------- dry-run gate
def merge_ranges(spans, align, n):
    out = []
    for a, b in sorted(spans):
        a = (a//align)*align
        b = min(n, -(-b//align)*align)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def gate(plan, snap, f):
    PL, _ = runner(plan)
    F, C = PL.F, PL.C
    cfg = PL.load_config(plan.runner_config)
    s = PL.snapshot(cfg, snap)
    soap = F.Soap(F.Store(cfg['data_root']), PL.paths(cfg, snap)[1])
    rows = soap.scan(F.SELECTION_COLUMNS, PL.central_selection(cfg))
    ids = soap.read('InputHalos/HaloCatalogueIndex', rows)
    centre_raw = soap.read('InputHalos/HaloCentre', rows, C.MPC_CM)/s.a    # as pipeline.catalogue (no wrap)
    centre = centre_raw % s.box_size_cmpc
    r200 = soap.read('SO/200_crit/SORadius', rows, C.MPC_CM)
    m200 = soap.read('SO/200_crit/TotalMass', rows, C.MSUN_G)
    cell = s.cell_of(centre)
    fcells = s.read_order(np.flatnonzero((s.cell_file == f) & (s.counts > 0)))
    n_this = int(s.counts[s.cell_file == f].sum())
    cap_rows = int(float(plan.dry['row_cap_bytes'])//84)
    reach = cfg['storage_edges'][-1]*r200/s.a
    chosen, best = [], None
    for k in range(1, len(fcells) + 1):
        take = np.flatnonzero(np.isin(cell, fcells[:k]))
        if not len(take):
            continue
        h, c = PL.sphere_cells(centre_raw[take], reach[take], s.cell_size_cmpc, s.dimension, s.lookup, s.box_size_cmpc,
                               .1*s.cell_size_cmpc)
        need = np.unique(c[s.cell_file[c] == f])
        spans = [(int(s.cell_offset[x]), int(s.cell_offset[x] + s.counts[x])) for x in need if s.counts[x] > 0]
        rr = merge_ranges(spans, S.HDF5_CHUNK, n_this)
        nrows = int(sum(b - a for a, b in rr))
        if nrows > cap_rows:
            break
        best = dict(k=k, take=take, need=need, ranges=rr, nrows=nrows,
                    other_file_cells=int(np.sum(s.cell_file[np.unique(c)] != f)))
        if k >= int(plan.dry.get('max_gate_cells', 64)):
            break
    if best is None:
        raise RuntimeError('no gate fits the row cap')
    take = best['take']
    g = dict(rule=f'measured centrals centred in the first {best["k"]} non-empty cells of chunk file {f} in read order '
                  f'(largest k whose touched file-{f} cells, aligned to 2^20 rows, fit {plan.dry["row_cap_bytes"]/1e9:.1f} GB '
                  f'decoded at 84 B per gas particle); their storage_edges[-1] R200c spheres (+0.1 cell pad, '
                  f'pipeline.catalogue sphere_cells) define the cells extraction reads',
             snapshot=snap, file=f, n_file_cells=int(len(fcells)), gate_cells=fcells[:best['k']].tolist(),
             n_gate=int(len(take)), ids=np.sort(ids[take]).astype(int).tolist(),
             log10_m200c_min=float(np.log10(m200[take].min())), log10_m200c_max=float(np.log10(m200[take].max())),
             n_above_13=int(np.sum(m200[take] >= 1e13)), n_above_14=int(np.sum(m200[take] >= 1e14)),
             cells_needed_in_file=best['need'].tolist(), cells_touched_in_other_files=best['other_file_cells'],
             row_ranges=best['ranges'], streamed_rows=best['nrows'], chunk_rows=n_this,
             streamed_fraction=best['nrows']/n_this, streamed_bytes_est=best['nrows']*84)
    soap.close(); s.close()
    S.write_json(plan.out_state(snap)/'gate.json', g)
    print(json.dumps({k: v for k, v in g.items() if k not in ('ids', 'gate_cells', 'cells_needed_in_file', 'row_ranges')}))


# ---------------------------------------------------------------------- verify
def content_gate(PL, cfg, root, meta, s, f, ck_rows, ck_path, min_eval):
    import h5py
    cat = np.load(root/'catalogue.npz')
    cells, ptr, halo = cat['csr_cells'], cat['csr_ptr'], cat['csr_halo']
    n = int(meta['n_haloes'])
    per_entry_file = np.repeat(s.cell_file[cells], np.diff(ptr))
    n_all = np.bincount(halo, minlength=n)
    n_in = np.bincount(halo[per_entry_file == f], minlength=n)
    single = (n_all > 0) & (n_all == n_in)
    y200, ngas = cat['Y200_noagn'], cat['Ngas200']
    end = int(np.searchsorted(cfg['storage_edges'], 1.))
    pos = {int(h): k for k, h in enumerate(ck_rows)}
    eval_h = [h for h in np.flatnonzero(single) if int(h) in pos and y200[h] > 0]
    dy, dn = [], []
    with h5py.File(ck_path, 'r') as fh:
        d = fh['sums']
        for h in eval_h:
            a = d[pos[int(h)]]
            dy.append(a[:, :, 0, 3, :end].sum()/y200[h] - 1)
            dn.append(a[:, :, :, 0, :end].sum() - ngas[h])
    dy, dn = np.abs(np.array(dy)), np.array(dn)
    res = dict(n_single_file=int(single.sum()), n_eval=len(eval_h), end_shell=end,
               median_abs_dY=float(np.median(dy)) if len(dy) else None,
               p99_abs_dY=float(np.quantile(dy, .99)) if len(dy) else None,
               max_abs_dY=float(dy.max()) if len(dy) else None,
               median_dN=float(np.median(dn)) if len(dn) else None, max_abs_dN=float(np.abs(dn).max()) if len(dn) else None,
               min_eval=min_eval, limits=dict(median=MEDIAN_LIMIT, p99=P99_LIMIT))
    res['passed'] = bool(len(dy) >= min_eval and res['median_abs_dY'] < MEDIAN_LIMIT and res['p99_abs_dY'] < P99_LIMIT)
    return res, dict(halo=np.array(eval_h), dY=dy, dN=dn)


def verify(plan, snap, f):
    import h5py
    PL, GG = runner(plan)
    cfg = PL.load_config(plan.runner_config)
    root = PL.output(cfg, snap)
    t0 = time.time()
    res = dict(snapshot=snap, file=f, utc_start=S.utc(), checks={})
    chk = res['checks']
    meta = json.loads((root/'catalogue.json').read_text())
    token = PL.identity(cfg, snap)[0]
    chk['catalogue_identity_current'] = meta['identity'] == token
    ck = root/'files'/f'file_{f:03d}.hdf5'
    rec = json.loads(ck.with_suffix('.json').read_text())
    chk['checkpoint_identity'] = rec['identity'] == token
    ck_sha = S.sha256_file(ck)
    chk['checkpoint_sha256'] = rec['sha256'] == ck_sha
    s = PL.snapshot(cfg, snap)
    cat = np.load(root/'catalogue.npz')
    cells = cat['csr_cells'][s.cell_file[cat['csr_cells']] == f]
    expect = np.unique(np.concatenate([cat['csr_halo'][cat['csr_ptr'][j]:cat['csr_ptr'][j+1]]
                                       for j in np.searchsorted(cat['csr_cells'], cells)])) if len(cells) else np.array([], int)
    with h5py.File(ck, 'r') as fh:
        ck_rows = fh['rows'][...]
        chk['checkpoint_identity_attr'] = fh.attrs['identity'] == token
        for name in ('sums', 'xray_sums', 'noise_sums'):
            arr_ok = True
            if name in fh and fh[name].shape[0]:
                d = fh[name]
                for k in range(0, d.shape[0], max(1, d.shape[0]//16)):
                    arr_ok &= bool(np.isfinite(d[k]).all())
            chk[f'{name}_finite_sample'] = bool(arr_ok)
    chk['checkpoint_rows_equal_csr_selection'] = bool(np.array_equal(np.sort(ck_rows), expect))
    res['n_rows'] = int(len(ck_rows))
    # gas grid
    gpath = root/'grid_files'/f'gas_grid_{f:03d}.hdf5'
    grec = json.loads(gpath.with_suffix('.json').read_text())
    gtok = GG.grid_identity(cfg, snap)[0]
    chk['grid_identity'] = grec['identity'] == gtok
    chk['grid_sha256'] = gpath.exists() and grec['sha256'] == S.sha256_file(gpath)
    n_stub = int(s.counts[s.cell_file == f].sum())
    replica = plan.chunk(snap, f)
    with h5py.File(replica, 'r') as r:
        n_header = int(np.asarray(r['Header'].attrs['NumPart_ThisFile']).reshape(-1)[0])
        n_rows_ds = int(r['PartType0/Masses'].shape[0])
    with h5py.File(PL.paths(cfg, snap)[2]/f'membership_{snap:04d}.{f}.hdf5', 'r') as m:
        n_member = int(m['PartType0/GroupNr_bound'].shape[0])
    res['particles'] = dict(grid=grec['particles'], stub_cells=n_stub, replica_header=n_header, replica_rows=n_rows_ds,
                            membership=n_member)
    chk['particles_consistent'] = len({grec['particles'], n_stub, n_header, n_rows_ds, n_member}) == 1
    chk['grid_conservation'] = grec['conservation_max_rel'] <= cfg['gas_grid']['conservation_rtol']
    rep = S.read_json(plan.replica_receipt(snap, f), {}) or {}
    if plan.cosma_particles(snap):              # VR1: hypernova-particle outputs have no replica (symlinked chunk)
        chk['replica_receipt'] = bool(rep.get('window_check', {}).get('passed')) and rep.get('file_bytes') == replica.stat().st_size
    else:
        chk['hypernova_chunk_link'] = replica.is_symlink() and os.readlink(replica) == str(plan.hyper_chunk(snap, f))
    partial = rep.get('partial_rows')
    if partial:     # dry run: every file-f cell extraction reads must lie inside the streamed rows
        inside = all(any(a <= int(s.cell_offset[c]) and int(s.cell_offset[c] + s.counts[c]) <= b for a, b in partial)
                     for c in cells if s.counts[c] > 0)
        chk['dry_gate_cells_streamed'] = bool(inside)
    min_eval = int(plan.dry['content_min_eval']) if plan.dry else int(plan['limits']['content_min_eval'])
    res['content_gate'], arrays = content_gate(PL, cfg, root, meta, s, f, ck_rows, ck, min_eval)
    (plan.receipts/'verify').mkdir(parents=True, exist_ok=True)
    np.savez_compressed(plan.receipts/'verify'/f'{snap:04d}_{f:03d}_content.npz', **arrays)
    chk['content_gate'] = res['content_gate']['passed']
    s.close()
    res['grid_receipt'] = {k: grec.get(k) for k in ('particles', 'particles_deposited', 'particles_recent_AGN_excluded',
                                                   'conservation_max_rel', 'process_cpu_seconds', 'max_rss_GiB')}
    res['checkpoint_receipt'] = {k: rec.get(k) for k in ('n_halo_parts', 'passes', 'slots', 'cells_read', 'particles_read',
                                                       'process_cpu_seconds', 'peak_scratch_bytes', 'max_rss_GiB')}
    res['passed'] = all(bool(v) for v in chk.values())
    res.update(utc_end=S.utc(), wall_s=time.time() - t0, partial_replica=bool(partial))
    S.write_json(plan.verify_receipt(snap, f), res)
    print(json.dumps(dict(file=f, passed=res['passed'], failed=[k for k, v in chk.items() if not v],
                          content=res['content_gate']['median_abs_dY'], n_eval=res['content_gate']['n_eval'])))
    return 0 if res['passed'] else 1


# ---------------------------------------------------------------------- delete
def delete(plan, snap, f):
    if not plan.cosma_particles(snap):          # VR1
        raise RuntimeError('refused: hypernova-particle output (symlinked chunk files are never deleted)')
    v = S.read_json(plan.verify_receipt(snap, f))
    if not v or not v.get('passed'):
        raise RuntimeError('refused: no passed verification for this chunk')
    rep = S.read_json(plan.replica_receipt(snap, f))
    path = plan.chunk(snap, f)
    if not rep or rep['local'] != str(path) or not str(path).startswith(str(plan.mirror) + '/'):
        raise RuntimeError('refused: replica not ours (receipt/path mismatch)')
    size = path.stat().st_size
    if size != rep['file_bytes']:
        raise RuntimeError(f'refused: replica size {size} != receipt {rep["file_bytes"]}')
    rec = dict(utc=S.utc(), kind='replica', snapshot=snap, file=f, path=str(path), bytes=size,
               sha256_at_build=rep['sha256'], reason='raw gas replica (user rule 2026-11-25: not kept); checkpoint and '
               'grid file verified (receipts/verify)', verify_receipt=str(plan.verify_receipt(snap, f)),
               cosma_bytes_of_build=rep.get('cosma_bytes'))
    if plan['limits'].get('rehash_before_delete'):
        rec['sha256_before_delete'] = S.sha256_file(path)
        if rec['sha256_before_delete'] != rep['sha256']:
            raise RuntimeError('refused: replica changed since build')
    S.write_json(plan.deletion_receipt(snap, f), dict(rec, state='deleting'))
    if f == 0:
        stub = plan.stub(snap)
        tmp = path.with_name(path.name + '.stub_tmp')
        shutil.copyfile(stub, tmp)
        tmp.replace(path)
        rec['replaced_by'] = dict(stub=str(stub), sha256=S.sha256_file(path))
        rec['gone'] = rec['replaced_by']['sha256'] == S.read_json(plan.out_state(snap)/'cosma_setup.json')['chunk0_stub']['sha256']
    else:
        path.unlink()
        rec['gone'] = not path.exists()
    rec['state'] = 'deleted' if rec['gone'] else 'FAILED'
    S.write_json(plan.deletion_receipt(snap, f), rec)
    print(json.dumps(dict(file=f, bytes=size, gone=rec['gone'])))
    return 0 if rec['gone'] else 3


def partials(plan):
    items = []
    roots = [plan.mirror] + [plan.replica_dir(s) for s in plan.outputs if plan.cosma_particles(s)]   # VR1: replica dirs
    for root in roots:
        for p in sorted(root.rglob('*.partial')) + sorted(root.rglob('*.stub_tmp')):
            if p.is_file() and not p.is_symlink():
                items.append(dict(path=str(p), bytes=p.stat().st_size, mtime=p.stat().st_mtime))
    for it in items:
        rec = dict(utc=S.utc(), kind='partial_replica', reason='unfinished build (failed, stopped or stale); raw gas '
                   'not kept', **it)
        name = Path(it['path']).name + f'.{S.stamp()}.json'
        S.write_json(plan.receipts/'deletion'/name, rec)
        Path(it['path']).unlink()
    print(json.dumps(dict(n=len(items), bytes=int(sum(i['bytes'] for i in items)))))


def inputs_delete(plan, snap, gate_request=False):
    """VR1: delete the staged inputs of output snap that the plan lists in delete_after_tail (membership: the 64 COSMA
    membership files; soap: a COSMA SOAP download), with one receipt (path, bytes, sha256 at download, mtime). Allowed only
    after receipts/complete_SSSS.json, or in a gate plan (plan key gate true) when asked explicitly. Symlinks (hypernova,
    gate links) and anything outside the mirror are never touched."""
    pol = plan.policy(snap)
    complete = (plan.receipts/f'complete_{snap:04d}.json').exists()
    if not complete and not (gate_request and plan.get('gate')):
        raise RuntimeError('refused: output not complete (receipts/complete_SSSS.json) and not a gate request')
    which = list(plan.get('delete_after_tail') or [])
    items = []
    if 'membership' in which and pol['membership'] == 'cosma':
        mr = S.read_json(plan.membership_receipt(snap)) or {}
        md = plan.membdir(snap)
        if md.is_symlink():
            raise RuntimeError(f'{md} is a symlink: not our download')
        for i, r in sorted((mr.get('files') or {}).items(), key=lambda kv: int(kv[0])):
            p = Path(r['local'])
            if not str(p).startswith(str(plan.mirror) + '/') or p.parent != md:
                raise RuntimeError(f'refused: {p} outside the mirror membership folder')
            if p.exists():
                if p.is_symlink() or p.stat().st_size != r['bytes']:
                    raise RuntimeError(f'refused: {p} is not the downloaded file (symlink or size)')
                items.append(dict(kind='membership', path=str(p), bytes=r['bytes'], sha256_at_download=r['sha256'],
                                  mtime=int(p.stat().st_mtime)))
    if 'soap' in which and pol['soap'] == 'cosma':
        sr = S.read_json(plan.soap_receipt(snap)) or {}
        p = plan.soap(snap)
        if p.exists():
            if p.is_symlink() or p.stat().st_size != sr.get('bytes'):
                raise RuntimeError(f'refused: {p} is not the downloaded SOAP file')
            items.append(dict(kind='soap', path=str(p), bytes=sr['bytes'], sha256_at_download=sr['sha256'],
                              mtime=int(p.stat().st_mtime)))
    if plan['limits'].get('rehash_before_delete'):
        for it in items:
            it['sha256_before_delete'] = S.sha256_file(it['path'])
            if it['sha256_before_delete'] != it['sha256_at_download']:
                raise RuntimeError(f'refused: {it["path"]} changed since download')
    rec = dict(utc=S.utc(), snapshot=snap, reason='staged COSMA inputs not kept after the output is complete (user rule: '
               'delete big files once not needed; re-download restores identical bytes and mtime)' if complete else
               'gate inputs (VR1 gate): raw COSMA downloads deleted', complete_receipt=complete, items=items,
               bytes=int(sum(i['bytes'] for i in items)), state='deleting')
    path = plan.inputs_deletion_receipt(snap)
    if path.exists():
        path = path.with_name(path.stem + f'.{S.stamp()}.json')
    S.write_json(path, rec)
    for it in items:
        Path(it['path']).unlink()
        it['gone'] = not Path(it['path']).exists()
    rec['state'] = 'deleted' if all(i['gone'] for i in items) else 'FAILED'
    rec['all_gone'] = all(i['gone'] for i in items)
    S.write_json(path, rec)
    print(json.dumps(dict(snap=snap, items=len(items), bytes=rec['bytes'], all_gone=rec['all_gone'], receipt=str(path))))
    return 0 if rec['all_gone'] else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['config', 'setup', 'gate', 'verify', 'delete', 'partials', 'inputs-delete'])
    ap.add_argument('--plan', required=True)
    ap.add_argument('--snap', type=int)
    ap.add_argument('--file', type=int)
    ap.add_argument('--gate-request', action='store_true', help='inputs-delete in a gate plan without a complete receipt')
    a = ap.parse_args()
    S.set_low_priority()
    plan = S.Plan(a.plan)
    if a.mode == 'config':
        return make_config(plan) or 0
    if a.mode == 'setup':
        return setup(plan, a.snap) or 0
    if a.mode == 'gate':
        return gate(plan, a.snap, a.file) or 0
    if a.mode == 'verify':
        return verify(plan, a.snap, a.file)
    if a.mode == 'delete':
        return delete(plan, a.snap, a.file)
    if a.mode == 'inputs-delete':
        return inputs_delete(plan, a.snap, a.gate_request)
    return partials(plan) or 0


if __name__ == '__main__':
    sys.exit(main())
