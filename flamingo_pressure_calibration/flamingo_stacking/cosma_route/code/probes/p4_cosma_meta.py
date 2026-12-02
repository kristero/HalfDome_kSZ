"""VR1 probe 4 (probe venv, small): COSMA fgas-8sigma membership file layout, top-file auxiliary links, /download headers
(membership + SOAP: Content-Length, Content-Encoding, Range), slice-response Content-Encoding. Every byte counted
(vr1_wire socket counter) and appended to the ledger given as argv[1]."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import vr1_wire
vr1_wire.install()
import numpy as np
import msgpack
from hdfstream.connection import Connection
from hdfstream.remote_file import RemoteFile
from hdfstream.config import get_config
LEDGER = Path(sys.argv[1])
RUN = 'FLAMINGO/L1_m9/fgas-8sigma'
server = get_config().resolve_alias('cosma', None)[0]
conn = Connection(server)
out = dict(server=server, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
w0 = vr1_wire.total()
mpath = f'{RUN}/snapshots/flamingo_0077/membership_0077/membership_0077.0.hdf5'
rf = RemoteFile(conn, mpath, max_depth=100, data_size_limit=0)
def walk(g, pre=''):
    res = {}
    for k in g.keys():
        o = g[k]
        if hasattr(o, 'shape'):
            res[pre + k] = dict(shape=list(o.shape), dtype=str(o.dtype), attrs={a: str(v)[:80] for a, v in dict(o.attrs).items()})
        else:
            res.update(walk(o, pre + k + '/'))
    return res
out['membership_layout'] = walk(rf)
out['membership_root_attrs'] = {k: str(v)[:120] for k, v in dict(rf.attrs).items()} if hasattr(rf, 'attrs') else None
tpath = f'{RUN}/snapshots/flamingo_0077/flamingo_0077.hdf5'
tf = RemoteFile(conn, tpath, max_depth=100, data_size_limit=0)
out['top_pt0_aux'] = {n: str(dict(tf['PartType0'][n].attrs).get('auxiliary file')) for n in tf['PartType0'].keys()
                      if 'auxiliary file' in dict(tf['PartType0'][n].attrs)}
out['top_header'] = {k: str(v) for k, v in dict(tf['Header'].attrs).items() if k in ('Redshift', 'NumPart_Total', 'NumFilesPerSnapshot', 'NumPart_Total_HighWord')}
out['wire_meta'] = vr1_wire.total() - w0
# download headers
def probe_download(path, nread, extra_headers):
    w = vr1_wire.total(); t0 = time.time()
    url = f'{server}/download/{path}'
    with conn.session.get(url, stream=True, headers=extra_headers, timeout=(30, 300)) as r:
        hdr = {k: v for k, v in r.headers.items()}
        got = 0
        if nread:
            for b in r.raw.stream(1 << 20, decode_content=False):
                got += len(b)
                if got >= nread:
                    break
    return dict(url=url, status=r.status_code, headers=hdr, body_bytes_read=got, wire_bytes=vr1_wire.total() - w,
                s=round(time.time() - t0, 2))
out['download_membership_identity'] = probe_download(mpath, 1 << 20, {'Accept-Encoding': 'identity'})
out['download_membership_gzip_ok'] = probe_download(mpath, 1 << 20, {'Accept-Encoding': 'gzip, deflate'})
out['download_membership_range'] = probe_download(mpath, 1 << 16, {'Accept-Encoding': 'identity', 'Range': 'bytes=1000-2047'})
out['download_soap_0073'] = probe_download(f'{RUN}/SOAP-HBT/halo_properties_0073.hdf5', 64 << 20, {'Accept-Encoding': 'identity'})
# slice response encoding
cpath = f'{RUN}/snapshots/flamingo_0077/swift_snapshot_0077/flamingo_0077.0.hdf5'
def probe_slice(name, a, b, accept):
    w = vr1_wire.total(); t0 = time.time()
    params = {'object': name, 'slice': [[a, b - a]]}
    payload = msgpack.packb(params)
    hdrs = {'Content-Type': 'application/x-msgpack'}
    if accept is not None:
        hdrs['Accept-Encoding'] = accept
    with conn.session.post(f'{server}/msgpack/{cpath}', data=payload, headers=hdrs, stream=True, timeout=(30, 300)) as r:
        hdr = dict(r.headers)
        raw = r.raw.read(decode_content=False)
    return dict(name=name, rows=b - a, accept=accept, status=r.status_code, headers=hdr, raw_body_bytes=len(raw),
                wire_bytes=vr1_wire.total() - w, s=round(time.time() - t0, 3))
out['slice_default_accept'] = probe_slice('PartType0/Masses', 0, 1 << 20, None)
out['slice_identity'] = probe_slice('PartType0/Masses', 0, 1 << 20, 'identity')
out['slice_gzip'] = probe_slice('PartType0/Masses', 0, 1 << 20, 'gzip')
out['slice_zstd_br'] = probe_slice('PartType0/Masses', 0, 1 << 20, 'zstd, br')
out['wire_total'] = vr1_wire.total()
with open(LEDGER, 'a') as f:
    f.write(json.dumps(dict(utc=out['utc'], kind='probe4_meta_headers', wire_bytes=out['wire_total'],
                            decoded_payload_bytes=None, note='metadata, 4 download header probes (bounded reads), 4 slice probes')) + '\n')
print(json.dumps(out, indent=1, default=str))
