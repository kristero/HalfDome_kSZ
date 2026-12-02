"""VR1 G2 diagnosis (read-only): Coordinates of 0077 chunk 17 rows [0, 2^22): replica (COSMA server-decoded) vs the
hypernova chunk decoded by THIS venv's HDF5. Run in both venvs; writes npy of the local decode + stats JSON.
    python g2_coord_diag.py --tag prod|probe --out-dir D"""
import argparse, json, sys
from pathlib import Path
import numpy as np, h5py
ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); ap.add_argument('--out-dir', required=True); a = ap.parse_args()
REP = '/data1/nagainis_vr1/replicas_B/0077/flamingo_0077.17.hdf5'
HYP = '/net/hypernova/data2/FLAMINGO/L1000N1800/HYDRO_STRONGEST_AGN/snapshots/flamingo_0077/flamingo_0077.17.hdf5'
n = 2**22
with h5py.File(REP, 'r') as r, h5py.File(HYP, 'r') as h:
    x = r['PartType0/Coordinates'][0:n]
    d = h['PartType0/Coordinates']
    y = d[0:n]
    so = d.id.get_create_plist()
    filt = [so.get_filter(i) for i in range(so.get_nfilters())]
    attrs = {k: str(v)[:100] for k, v in d.attrs.items()}
diff = x != y
ad = np.abs(x - y)
rel = ad/np.maximum(np.abs(y), 1e-300)
ulp = np.abs(x.view(np.int64) - y.view(np.int64))
res = dict(tag=a.tag, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version, rows=n, n_elements=int(x.size),
           n_differing=int(diff.sum()), frac_differing=float(diff.mean()), max_abs=float(ad.max()), max_rel=float(rel.max()),
           max_ulp=int(ulp.max()), ulp_hist={int(k): int(v) for k, v in zip(*np.unique(ulp[diff], return_counts=True))} if diff.any() else {},
           examples=[[float(x.flat[i]), float(y.flat[i])] for i in np.flatnonzero(diff.ravel())[:5]],
           filters=[(f[0], f[1], list(f[2])) for f in filt], attrs=attrs)
Path(a.out_dir).mkdir(parents=True, exist_ok=True)
np.save(Path(a.out_dir)/f'coord_local_decode_{a.tag}.npy', y)
Path(a.out_dir, f'coord_diag_{a.tag}.json').write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != 'attrs'}, default=str)[:2500])
