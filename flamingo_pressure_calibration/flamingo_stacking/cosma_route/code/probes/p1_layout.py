"""VR1 probe 1 (read-only; argv[1] = hyper (production venv: HDF5 1.14.2 reads the DMantissa9 fields) or cosma (probe venv)): hypernova fgas-8sigma 0077 layout + COSMA listings of the fgas-8sigma run (metadata only).
Runs in the AW probe venv (hdfstream + h5py). Prints JSON."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import h5py
out = {}
PART = sys.argv[1]
H = Path('/net/hypernova/data2/FLAMINGO/L1000N1800/HYDRO_STRONGEST_AGN')
for s in ((74, 77) if PART == 'hyper' else ()):
    d = H/'snapshots'/f'flamingo_{s:04d}'
    names = sorted(os.listdir(d))
    top = d/f'flamingo_{s:04d}.hdf5'
    rec = dict(n_entries=len(names), top_exists=top.exists(), others=[n for n in names if not n.startswith(f'flamingo_{s:04d}.')][:10],
               n_chunks=len([n for n in names if n.count('.') == 2]), total_bytes=sum((d/n).stat().st_size for n in names))
    if top.exists():
        with h5py.File(top, 'r') as f:
            rec['top_bytes'] = top.stat().st_size
            h = f['Header'].attrs
            rec['NumFilesPerSnapshot'] = int(np.asarray(h['NumFilesPerSnapshot']).ravel()[0])
            rec['Redshift'] = float(np.asarray(h['Redshift']).ravel()[0])
            rec['groups'] = list(f.keys())
            g = f['PartType0']
            rec['pt0'] = {n: dict(shape=list(g[n].shape), dtype=str(g[n].dtype), virtual=bool(g[n].is_virtual),
                                  aux='auxiliary file' in g[n].attrs) for n in g}
            ds = g['Masses']
            if ds.is_virtual:
                rec['virtual_source_example'] = [v.file_name for v in ds.virtual_sources()[:2]]
    c0 = d/f'flamingo_{s:04d}.0.hdf5'
    with h5py.File(c0, 'r') as f:
        g = f['PartType0']
        rec['chunk0'] = dict(NumPart_ThisFile=np.asarray(f['Header'].attrs['NumPart_ThisFile']).tolist(),
                             fields={n: [list(g[n].shape), str(g[n].dtype), g[n].chunks, g[n].compression,
                                         list(g[n].filters().keys()) if hasattr(g[n], 'filters') else None] for n in
                                     ('Coordinates', 'SmoothingLengths', 'Masses', 'Densities', 'ComptonYParameters',
                                      'ElectronNumberDensities', 'Temperatures', 'LastAGNFeedbackScaleFactors',
                                      'XrayLuminosities', 'StarFormationRates') if n in g},
                             has_named_columns='SubgridScheme/NamedColumns/XrayLuminosities' in f,
                             named=[x.decode() for x in f['SubgridScheme/NamedColumns/XrayLuminosities'][:]] if 'SubgridScheme/NamedColumns/XrayLuminosities' in f else None,
                             membership_in_chunk=[n for n in g if 'Group' in n or 'HBT' in n.upper()])
    out[f'hypernova_{s:04d}'] = rec
out['hypernova_soap'] = sorted(os.listdir(H/'SOAP-HBT'))
if PART == 'hyper':
    print(json.dumps(out, indent=1, default=str)); sys.exit(0)
# COSMA listings
from hdfstream.connection import Connection
from hdfstream.config import get_config
server = get_config().resolve_alias('cosma', None)[0]
conn = Connection(server)
def listing(p):
    t0 = time.time()
    r = conn.request_path(p)
    return dict(dirs=sorted((r.get('directories') or {}).keys()), files={k: (v if not isinstance(v, dict) else v) for k, v in (r.get('files') or {}).items()}, s=round(time.time()-t0, 2))
out['server'] = server
l = listing('FLAMINGO/L1_m9')
out['cosma_L1_m9_dirs'] = l['dirs']
cand = [d for d in l['dirs'] if '8' in d and 'fgas' in d.lower()]
out['cosma_fgas8_candidates'] = cand
for c in cand:
    run = f'FLAMINGO/L1_m9/{c}'
    lr = listing(run)
    out[f'cosma_{c}'] = dict(dirs=lr['dirs'], files=list(lr['files'])[:20])
    ls = listing(f'{run}/snapshots')
    out[f'cosma_{c}_snapshots'] = ls['dirs']
    for s in (77, 73):
        sd = f'{run}/snapshots/flamingo_{s:04d}'
        lsd = listing(sd)
        out[f'cosma_{c}_{s:04d}'] = dict(dirs=lsd['dirs'], files=lsd['files'])
        for sub in lsd['dirs']:
            lx = listing(f'{sd}/{sub}')
            fl = lx['files']
            ex = next(iter(fl.items())) if fl else None
            out[f'cosma_{c}_{s:04d}_{sub}'] = dict(n_files=len(fl), example=ex, total=int(sum((v.get('size') if isinstance(v, dict) else v) or 0 for v in fl.values())))
    if 'SOAP-HBT' in lr['dirs']:
        lh = listing(f'{run}/SOAP-HBT')
        out[f'cosma_{c}_soap'] = dict(dirs=lh['dirs'][:5], files={k: v for k, v in lh['files'].items() if any(f'_{s:04d}' in k for s in (17, 37, 47, 57, 62, 67, 71, 73, 75, 77))})
print(json.dumps(out, indent=1, default=str))
