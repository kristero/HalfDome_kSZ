"""VR1 gate G2 (production venv, leukermeer, nice 19, read-only): the COSMA-streamed gas-only replica of 0077 chunk 17
(gate B, built by the route's s1_cosma build) against the hypernova chunk file flamingo_0077.17.hdf5, byte for byte.

    python g2_compare.py --replica R --hyper H --out J [--block-rows 4194304]

For each of the ten v2 gas fields (s1_common.V2_FIELDS): dtype, shape and every value (blocks of --block-rows rows,
compared as raw bytes of the decoded arrays: h5py decodes the hypernova chunk's lossy/gzip filters locally, the COSMA
server decoded them before streaming); dataset attributes (the runner reads unit conversion factors from them);
Header NumPart_ThisFile; and the chunk's SubgridScheme/NamedColumns/XrayLuminosities column names. A field that differs
reports the first differing row block and the number of differing elements in it.
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, '/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route/code')
import s1_common as S  # noqa: E402


def attrs(d):
    out = {}
    for k, v in d.attrs.items():
        v = np.asarray(v)
        out[k] = v.tobytes().hex() if v.dtype.kind not in 'OU' else str(v.tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replica', required=True)
    ap.add_argument('--hyper', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--block-rows', type=int, default=2**22)
    a = ap.parse_args()
    S.set_low_priority()
    t0 = time.time()
    res = dict(replica=a.replica, hyper=a.hyper, utc_start=S.utc(), fields={})
    with h5py.File(a.replica, 'r') as r, h5py.File(a.hyper, 'r') as h:
        res['numpart_thisfile'] = dict(replica=np.asarray(r['Header'].attrs['NumPart_ThisFile']).tolist(),
                                       hyper=np.asarray(h['Header'].attrs['NumPart_ThisFile']).tolist())
        res['numpart_gas_equal'] = res['numpart_thisfile']['replica'][0] == res['numpart_thisfile']['hyper'][0]
        nc = 'SubgridScheme/NamedColumns/XrayLuminosities'
        res['xray_named_columns'] = dict(replica=[str(x) for x in r[nc][...].tolist()] if nc in r else None,
                                         hyper=[str(x) for x in h[nc][...].tolist()])
        for name in S.V2_FIELDS:
            dr, dh = r[f'PartType0/{name}'], h[f'PartType0/{name}']
            f = dict(dtype=[str(dr.dtype), str(dh.dtype)], shape=[list(dr.shape), list(dh.shape)],
                     replica_filters=list(dr._filters.keys()), hyper_filters=list(dh._filters.keys()))
            f['attrs_equal'] = attrs(dr) == attrs(dh)
            if not f['attrs_equal']:
                f['attrs_replica'], f['attrs_hyper'] = attrs(dr), attrs(dh)
            same = dr.dtype == dh.dtype and dr.shape == dh.shape
            tf = time.time()
            n = int(dh.shape[0])
            nbytes, first_bad = 0, None
            if same:
                for a0 in range(0, n, a.block_rows):
                    b0 = min(n, a0 + a.block_rows)
                    x, y = dr[a0:b0], dh[a0:b0]
                    nbytes += x.nbytes
                    if x.tobytes() != y.tobytes():
                        same = False
                        first_bad = dict(rows=[a0, b0], n_differing=int(np.sum(x.view(np.uint8) != y.view(np.uint8))))
                        break
            f.update(byte_equal=bool(same), bytes_compared=int(nbytes), first_bad_block=first_bad, s=round(time.time() - tf, 1))
            res['fields'][name] = f
            print(json.dumps(dict(field=name, byte_equal=f['byte_equal'], attrs_equal=f['attrs_equal'], s=f['s'])), flush=True)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res.update(all_fields_byte_equal=all(v['byte_equal'] for v in res['fields'].values()),
               all_attrs_equal=all(v['attrs_equal'] for v in res['fields'].values()),
               total_bytes_compared=int(sum(v['bytes_compared'] for v in res['fields'].values())),
               wall_s=round(time.time() - t0, 1), cpu_s=round(ru.ru_utime + ru.ru_stime, 1), max_rss_GiB=round(ru.ru_maxrss/2**20, 2),
               utc_end=S.utc())
    res['passed'] = bool(res['all_fields_byte_equal'] and res['all_attrs_equal'] and res['numpart_gas_equal']
                         and res['xray_named_columns']['replica'] in (None, res['xray_named_columns']['hyper']))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(passed=res['passed'], bytes=res['total_bytes_compared'], wall_s=res['wall_s'])))


if __name__ == '__main__':
    main()
