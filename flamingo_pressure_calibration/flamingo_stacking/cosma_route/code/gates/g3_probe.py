"""VR1 gate G3 probes (probe venv, plan host leukermeer, nice 19). Every TLS byte received is counted (s1_common wire
counter) and one ledger line per probe is appended to --ledger. COSMA requests hold slots of the shared pool
(/tmp/nagainis_cosma_slots, 4 slots: the AW cap holds across the route and the probes).

    python g3_probe.py throughput --streams N --seconds 30 --byte-cap GB --ledger L --out J
        N threads, each with its own connection, read consecutive 2^21-row slices of PartType0/Coordinates from its own
        0077 chunk file (20 + thread), exactly the request shape of the route builds; data discarded. Stops issuing new
        requests at --seconds or when the decoded bytes reach --byte-cap (requests in flight finish). Aggregate MB/s =
        decoded bytes / wall time of the window; wire/decoded ratio from the counter.
    python g3_probe.py xraycol --ledger L --out J
        0077 chunk 17 PartType0/XrayLuminosities rows [0, 2^20): ds[a:b, 2] (ROSAT column only) vs ds[a:b][:, 2] (full
        read): byte-equal? bytes on the wire of each. NamedColumns read for the column order.
    python g3_probe.py listing --ledger L --out J
        re-measures the probe-1 COSMA listings (run, output dirs, SOAP dir) on the wire.
    python g3_probe.py h5check --out J
        local only (no COSMA): can the probe venv (h5py 3.16) read SOAP-HBT catalogue columns and membership datasets used
        by s1_cosma.windows_equal / stage_soap? (hypernova SOAP 0077 and a staged gate-A membership file)
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

CODE = Path('/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route/code')
sys.path.insert(0, str(CODE))
import s1_common as S  # noqa: E402

RUN = 'FLAMINGO/L1_m9/fgas-8sigma'
SLOTS = '/tmp/nagainis_cosma_slots'


def cosma():
    S.install_wire_counter()
    from hdfstream.connection import Connection
    from hdfstream.remote_file import RemoteFile
    from hdfstream.config import get_config
    server = get_config().resolve_alias('cosma', None)[0]
    return server, Connection, RemoteFile


def chunk_path(f):
    return f'{RUN}/snapshots/flamingo_0077/swift_snapshot_0077/flamingo_0077.{f}.hdf5'


def throughput(a):
    server, Connection, RemoteFile = cosma()
    S.set_host('leukermeer')
    cap = a.byte_cap*1e9
    lock = threading.Lock()
    tot = dict(bytes=0, requests=0)
    per = []
    stop_at = [None]
    t_start = [None]
    w0 = S.wire_total()

    def worker(k):
        conn = Connection(server)
        rf = RemoteFile(conn, chunk_path(20 + k), max_depth=100, data_size_limit=0)
        ds = rf['PartType0/Coordinates']
        n = int(ds.shape[0])
        start = 0
        mine = []
        while True:
            with lock:
                if time.time() >= stop_at[0] or tot['bytes'] >= cap or start >= n:
                    break
            b = min(n, start + S.ROWS_PER_REQUEST)
            with S.stream_slot(SLOTS, 4, f'g3 throughput thread {k}'):
                t0 = time.time()
                arr = np.asarray(ds[start:b])
                dt = time.time() - t0
            with lock:
                tot['bytes'] += arr.nbytes
                tot['requests'] += 1
            mine.append(dict(rows=[start, b], bytes=int(arr.nbytes), s=round(dt, 3)))
            start = b
            del arr
        per.append(dict(thread=k, file=20 + k, requests=len(mine), bytes=int(sum(m['bytes'] for m in mine)),
                        busy_s=round(sum(m['s'] for m in mine), 2)))
    # open the files first (metadata) so the window measures data requests only
    t_start[0] = time.time()
    stop_at[0] = t_start[0] + a.seconds
    th = [threading.Thread(target=worker, args=(k,)) for k in range(a.streams)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t_start[0]
    wire = S.wire_total() - w0
    res = dict(probe='throughput', streams=a.streams, seconds_target=a.seconds, byte_cap_GB=a.byte_cap, wall_s=round(wall, 2),
               decoded_bytes=tot['bytes'], requests=tot['requests'], wire_bytes=wire,
               wire_over_decoded=round(wire/max(1, tot['bytes']), 6),
               aggregate_MB_per_s=round(tot['bytes']/1e6/wall, 1), per_thread=per,
               note='wall includes opening the file metadata of each thread (one request per thread)')
    return res, wire


def xraycol(a):
    server, Connection, RemoteFile = cosma()
    S.set_host('leukermeer')
    conn = Connection(server)
    w0 = S.wire_total()
    rf = RemoteFile(conn, chunk_path(17), max_depth=100, data_size_limit=0)
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(rf['SubgridScheme/NamedColumns/XrayLuminosities'][...]).tolist()]
    ds = rf['PartType0/XrayLuminosities']
    w_meta = S.wire_total() - w0
    col = names.index('ROSAT')
    b = 2**20
    out = dict(probe='xraycol', file=chunk_path(17), named_columns=names, rosat_column=col, rows=[0, b],
               dataset_shape=list(ds.shape), dataset_dtype=str(ds.dtype), wire_metadata=w_meta)
    with S.stream_slot(SLOTS, 4, 'g3 xray column'):
        w = S.wire_total(); t0 = time.time()
        try:
            c = np.asarray(ds[0:b, col])
            out['column_slice'] = dict(ok=True, shape=list(c.shape), dtype=str(c.dtype), wire_bytes=S.wire_total() - w,
                                       s=round(time.time() - t0, 2))
        except Exception as exc:  # noqa: BLE001
            c = None
            out['column_slice'] = dict(ok=False, error=repr(exc)[:300], wire_bytes=S.wire_total() - w)
        w = S.wire_total(); t0 = time.time()
        full = np.asarray(ds[0:b])
        out['full_slice'] = dict(shape=list(full.shape), dtype=str(full.dtype), wire_bytes=S.wire_total() - w,
                                 s=round(time.time() - t0, 2))
    if c is not None:
        ref = np.ascontiguousarray(full[:, col])
        out['column_equals_full_read_column'] = bool(c.dtype == ref.dtype and c.shape == ref.shape and c.tobytes() == ref.tobytes())
        out['wire_ratio_column_over_full'] = round(out['column_slice']['wire_bytes']/max(1, out['full_slice']['wire_bytes']), 4)
    np.save(Path(a.out).with_suffix('.rosat_rows0_2p20.npy'), np.ascontiguousarray(full[:, col]))
    wire = S.wire_total() - w0
    out['wire_bytes'] = wire
    return out, wire


def listing(a):
    server, Connection, RemoteFile = cosma()
    conn = Connection(server)
    w0 = S.wire_total()
    paths = [RUN, f'{RUN}/snapshots', f'{RUN}/SOAP-HBT'] + [f'{RUN}/snapshots/flamingo_{s:04d}' for s in
                                                              (17, 37, 47, 57, 62, 67, 71, 73, 75, 77)]
    res = {}
    for p in paths:
        w = S.wire_total()
        r = conn.request_path(p)
        res[p] = dict(files=len(r.get('files') or {}), dirs=len(r.get('directories') or {}), wire_bytes=S.wire_total() - w)
    wire = S.wire_total() - w0
    return dict(probe='listing', listings=res, wire_bytes=wire), wire


def h5check(a):
    import h5py
    out = dict(probe='h5check', h5py=h5py.__version__, hdf5=h5py.version.hdf5_version)
    soap = '/net/hypernova/data2/FLAMINGO/L1000N1800/HYDRO_STRONGEST_AGN/SOAP-HBT/halo_properties_0077.hdf5'
    cols = ['InputHalos/HaloCatalogueIndex', 'InputHalos/IsCentral', 'SO/200_crit/TotalMass', 'SO/200_crit/SORadius']
    res = {}
    with h5py.File(soap, 'r') as f:
        res['header'] = {k: np.asarray(f['Header'].attrs[k]).tolist() for k in ('Redshift', 'NumSubhalos_Total') if k in f['Header'].attrs}
        for c in cols:
            try:
                d = f[c]
                v = d[0:4096]
                res[c] = dict(ok=True, dtype=str(d.dtype), filters=list(d._filters.keys()) if hasattr(d, '_filters') else None,
                              sample_sum=float(np.asarray(v, dtype=np.float64).sum()))
            except Exception as exc:  # noqa: BLE001
                res[c] = dict(ok=False, error=repr(exc)[:300])
    out['soap_hypernova_0077'] = res
    m = Path('/data2/nagainis/HalfDome_runtime/vr1_gate/A/mirror/L1000N1800/HYDRO_STRONGEST_AGN/SOAP-HBT/membership_0077/membership_0077.17.hdf5')
    if m.exists():
        with h5py.File(m, 'r') as f:
            d = f['PartType0/GroupNr_bound']
            out['membership_gateA_17'] = dict(ok=True, dtype=str(d.dtype), rows=int(d.shape[0]), sample=np.asarray(d[0:8]).tolist())
    return out, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['throughput', 'xraycol', 'listing', 'h5check'])
    ap.add_argument('--streams', type=int, default=1)
    ap.add_argument('--seconds', type=float, default=30.)
    ap.add_argument('--byte-cap', type=float, default=2.5)
    ap.add_argument('--ledger')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    S.set_low_priority()
    if a.mode == 'throughput' and not 1 <= a.streams <= 4:
        raise SystemExit('streams must be 1..4 (AW cap)')
    t0 = time.time()
    try:
        res, wire = dict(throughput=throughput, xraycol=xraycol, listing=listing, h5check=h5check)[a.mode](a)
    finally:
        if a.ledger and a.mode != 'h5check':
            S.log_line(a.ledger, kind=f'g3_{a.mode}', streams=a.streams if a.mode == 'throughput' else None,
                       wire_bytes=S.wire_total(), seconds=round(time.time() - t0, 1))
    res['utc'] = S.utc()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k not in ('per_thread', 'listings', 'soap_hypernova_0077')}, default=str))


if __name__ == '__main__':
    main()
