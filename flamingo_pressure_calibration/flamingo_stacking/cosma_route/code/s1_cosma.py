"""Stage 1 COSMA side (AW probe venv, hdfstream 0.0.28; plan host only): metadata setup and per-chunk gas-only replicas.

VR1 (BB VR1_fgas8_leukermeer_route, 2026-12-02) generalisation of the ST1 copy: plan host instead of maas; setup per source
policy (hypernova-particle outputs: listings + header and per-file gas counts from the hypernova files, no COSMA top or
stub); two new whole-file staging modes (exact bytes: GET <server>/download/<path>, Content-Length = listing size, sha256,
h5py check, 3 windows vs an independent hdfstream read, file mtime set to the COSMA last_modified so that the runner
identity, which records size and mtime of every membership file, is the same after a re-download):
    python s1_cosma.py membership --plan P --snap S [--files F ...]   the 64 HBT membership files -> mirror membership_SSSS/
    python s1_cosma.py soap --plan P --snap S                          SOAP-HBT halo_properties_SSSS.hdf5 -> mirror SOAP-HBT/
Receipts receipts/membership/SSSS.json, receipts/soap/SSSS.json; every COSMA byte (decoded payload and wire bytes counted on
the TLS socket) in receipts/cosma_ledger.jsonl. Replicas are checked against the replica directory's free space
(limits.replica_min_free_gib) instead of the schelde floor.

The route is the one G1_gasonly_staging tested end to end on L1_m9 0077 file 17 (G1 RESULTS step2_cosma; code
g1_cosma.py stream_into / window_check / chunk0_metadata / fetch_all), with the AW hbt_cosma operational lessons
(s1_common docstring): 2^21-row requests on `streams_per_build` threads, each request inside one flock slot on maas-local
/tmp (pool of `n_slots`, the AW cap of 4 concurrent COSMA streams over all our processes), values server-decoded,
written uncompressed in 2^20-row HDF5 chunks, then an independent window check on a fresh HTTP session.

    python s1_cosma.py setup --plan P --snap S
        COSMA listings (top, 64 chunk files, membership files: sizes), the COSMA virtual top file WHOLE
        (GET /download, Content-Length + sha256) -> state/SSSS/cosma_top_original.hdf5, and the chunk-0 metadata stub
        (Header, Cells tables, NamedColumns X-ray column names, PartType0 attrs, the ten v2 datasets as data-less stubs)
        -> state/SSSS/chunk0_stub.hdf5. Receipt state/SSSS/cosma_setup.json. No particle data.
    python s1_cosma.py build --plan P --snap S --file F [--rows a:b,a:b,...]
        Replica of chunk F in the mirror (the runner's data_root): Header attrs + the ten v2 PartType0 fields, all rows
        (production) or only the given row ranges (dry run; unstreamed rows keep the HDF5 fill value, Densities 1.0 and
        0 elsewhere, so they carry zero weight). F = 0 starts from the stub (metadata kept). Written to <name>.partial,
        window-checked, sha256, renamed. Receipt receipts/replica/SSSS_FFF.json; COSMA bytes in receipts/cosma_ledger.jsonl.
Exit codes (s1_common): 0 ok, 2 COSMA failure after retries, 3 local failure (disk, NFS, slot pool), 4 refused.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import resource
import shutil
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402

FILL = {'Densities': 1.0}        # every other field fills with 0 (dry-run partial replicas only)


class CosmaError(RuntimeError):
    pass


class LocalError(RuntimeError):
    pass


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(cpu_user_s=r.ru_utime, cpu_sys_s=r.ru_stime, max_rss_GiB=r.ru_maxrss/2**20)


class Cosma:
    """hdfstream access with byte accounting (G1 g1_cosma.Cosma); one Connection per thread."""

    def __init__(self):
        S.install_wire_counter()            # VR1: wire bytes for the ledger
        self.wire0 = S.wire_total()
        from hdfstream.connection import Connection
        from hdfstream.remote_file import RemoteFile
        from hdfstream.config import get_config
        self.Connection, self.RemoteFile = Connection, RemoteFile
        self.server = get_config().resolve_alias('cosma', None)[0]
        self.conn = Connection(self.server)
        self.lock = threading.Lock()
        self.bytes = 0
        self.requests = 0

    def add(self, n):
        with self.lock:
            self.bytes += int(n)
            self.requests += 1

    def wire(self):
        return S.wire_total() - self.wire0

    def new_conn(self):
        return self.Connection(self.server)

    @staticmethod
    def retry(fn, what, attempts=5):
        for k in range(attempts):
            try:
                return fn()
            except KeyError:
                raise
            except Exception as exc:  # noqa: BLE001
                if k == attempts - 1:
                    raise CosmaError(f'{what}: {exc!r}'[:500]) from exc
                print(json.dumps(dict(retry=what, attempt=k + 1, error=repr(exc)[:200])), flush=True)
                time.sleep(min(120, 10*2**k))

    def open(self, path, conn=None):
        return self.retry(lambda: self.RemoteFile(conn or self.conn, path, max_depth=100, data_size_limit=0), path)

    def listing(self, path):
        r = self.retry(lambda: self.conn.request_path(path), path)
        files = {k: (v.get('size') if isinstance(v, dict) else v) for k, v in (r.get('files') or {}).items()}
        mtimes = {k: v.get('last_modified') for k, v in (r.get('files') or {}).items() if isinstance(v, dict)}   # VR1 (ms)
        return dict(files=files, directories=sorted((r.get('directories') or {}).keys()), last_modified_ms=mtimes)

    def read(self, ds, a, b):
        out = np.asarray(self.retry(lambda: ds[a:b], f'{a}:{b}'))
        self.add(out.nbytes)
        return out

    def download(self, remote, local, expected):
        """Whole file through <server>/download/<path> (AW hc_fetch.download; G1)."""
        local = Path(local)
        part = local.with_name(local.name + '.partial')
        url = f'{self.server}/download/{remote}'
        t0 = time.time()

        def get():
            digest, got = hashlib.sha256(), 0
            with self.conn.session.get(url, stream=True, headers={'Accept-Encoding': 'identity'}, timeout=(30, 300)) as r:
                r.raise_for_status()
                length = int(r.headers.get('Content-Length', -1))
                if expected is not None and length != expected:
                    raise ValueError(f'Content-Length {length} != listing {expected}')
                with part.open('wb') as f:
                    for block in r.iter_content(chunk_size=8*2**20):
                        f.write(block)
                        digest.update(block)
                        got += len(block)
            if expected is not None and got != expected:
                raise ValueError(f'received {got} != {expected}')
            return digest.hexdigest(), got
        digest, got = self.retry(get, url)
        try:
            part.replace(local)
        except OSError as exc:
            raise LocalError(repr(exc)) from exc
        self.add(got)
        return dict(remote=remote, url=url, local=str(local), bytes=got, sha256=digest, wall_s=time.time() - t0)


def has(group, name):
    return name in list(group.keys())


def copy_attrs(src, dst):
    for k, v in dict(src).items():
        try:
            dst.attrs[k] = v
        except (TypeError, ValueError):
            dst.attrs[k] = np.asarray(v)


def fetch_all(cos, plan, path, items, consume, streams, what):
    """Stream items [(dataset, a, b)] of COSMA file `path` on `streams` threads (own HTTP session each); every request
    holds one flock slot (s1_common.stream_slot). consume(name, a, b, array) runs in THIS thread in arrival order.
    Failures are classed: CosmaError (remote, after retries) or LocalError (slot pool, local write)."""
    todo = queue.Queue()
    for it in items:
        todo.put(it)
    done = queue.Queue(maxsize=2*streams + 2)
    fails = []
    n_slots = int(plan['limits']['n_slots'])

    def worker(k):
        try:
            conn = cos.new_conn()
            rf = cos.open(path, conn)
            cache = {}
            while not fails:
                try:
                    name, a, b = todo.get_nowait()
                except queue.Empty:
                    return
                if name not in cache:
                    cache[name] = rf[name]
                ds = cache[name]
                buf = np.empty((b - a,) + tuple(ds.shape[1:]), dtype=ds.dtype)
                try:
                    slot_ctx = S.stream_slot(plan.slot_dir, n_slots, f'{what} {name}[{a}:{b}]')
                    slot = slot_ctx.__enter__()
                except S.SlotError as exc:
                    raise LocalError(repr(exc)) from exc
                try:
                    t0 = time.monotonic()
                    cos.retry(lambda: ds.read_direct(buf, np.s_[a:b]), f'{path}:{name}[{a}:{b}]')
                    dt = time.monotonic() - t0
                finally:
                    try:
                        slot_ctx.__exit__(None, None, None)
                    except Exception:  # noqa: BLE001  (releasing a slot never fails a request)
                        pass
                cos.add(buf.nbytes)
                done.put((name, a, b, buf, dt, slot))
        except Exception as exc:  # noqa: BLE001
            fails.append(exc)
        finally:
            done.put(None)

    threads = [threading.Thread(target=worker, args=(k,), daemon=True) for k in range(streams)]
    t0 = time.time()
    for t in threads:
        t.start()
    finished, ended, nbytes, req_s, seen = 0, 0, 0, 0.0, set()
    while ended < streams:
        got = done.get()
        if got is None:
            ended += 1
            continue
        name, a, b, buf, dt, _ = got
        if (name, a, b) in seen:
            fails.append(LocalError(f'duplicate {name}[{a}:{b}]'))
            continue
        seen.add((name, a, b))
        try:
            consume(name, a, b, buf)
        except Exception as exc:  # noqa: BLE001
            fails.append(LocalError(f'local write {name}[{a}:{b}]: {exc!r}'))
            break
        finished += 1
        nbytes += buf.nbytes
        req_s += dt
        if finished % 32 == 0:
            print(json.dumps(dict(path=path.split('/')[-1], done=finished, of=len(items), MB=round(nbytes/1e6),
                                  MB_s=round(nbytes/1e6/(time.time() - t0), 1))), flush=True)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
            if rss > float(plan['limits'].get('build_rss_stop_gib', 8)):
                fails.append(LocalError(f'build max RSS {rss:.1f} GiB'))
                break
    if fails:
        local = [f for f in fails if isinstance(f, LocalError)]
        raise (local[0] if local else fails[0] if isinstance(fails[0], CosmaError) else CosmaError(repr(fails[0])))
    if finished != len(items):
        raise CosmaError(f'transfer incomplete {finished}/{len(items)}')
    wall = time.time() - t0
    return dict(requests=finished, bytes=nbytes, wall_s=wall, MB_per_s=nbytes/1e6/wall, request_s_sum=req_s,
                streams=streams, rows_per_request=S.ROWS_PER_REQUEST)


def window_check(cos, remote, local, names, ranges, seed):
    """Fresh HTTP session; byte-identical windows: 3 random 4096-row windows + first/last 16 rows of the STREAMED
    ranges per dataset (G1 window_check)."""
    import h5py
    rf = cos.open(remote, cos.new_conn())
    rng = np.random.default_rng(seed)
    res = {}
    try:
        f = h5py.File(local, 'r')
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    with f:
        for name in names:
            n = int(f[name].shape[0])
            rr = ranges or [(0, n)]
            spans = []
            for _ in range(3):
                a, b = rr[int(rng.integers(0, len(rr)))]
                s0 = int(rng.integers(a, max(a + 1, b - 4096)))
                spans.append((s0, min(b, s0 + 4096)))
            spans += [(rr[0][0], rr[0][0] + 16), (rr[-1][1] - 16, rr[-1][1])]
            ok = []
            for a, b in spans:
                r = cos.read(rf[name], a, b)
                m = f[name][a:b]
                ok.append(bool(r.dtype == m.dtype and r.shape == m.shape and r.tobytes() == m.tobytes()))
            res[name] = dict(windows=spans, identical=ok)
    return dict(passed=all(all(v['identical']) for v in res.values()), per_dataset=res)


def chunk0_stub(cos, remote, local):
    """Chunk 0 metadata v2 reads (G1 trace) + the ten v2 datasets as data-less stubs (G1 chunk0_metadata)."""
    import h5py
    rf = cos.open(remote)
    info = dict(remote=remote, local=str(local), copied=[], stubs={})
    part = Path(str(local) + '.partial')
    with h5py.File(part, 'w') as out:
        copy_attrs(rf['Header'].attrs, out.require_group('Header'))
        cg = out.require_group('Cells')
        copy_attrs(rf['Cells'].attrs, cg)
        copy_attrs(rf['Cells/Meta-data'].attrs, cg.require_group('Meta-data'))
        for q in ('Counts', 'Files', 'OffsetsInFile'):
            rds = rf[f'Cells/{q}/PartType0']
            arr = cos.read(rds, 0, int(rds.shape[0]))
            d = cg.require_group(q).create_dataset('PartType0', data=arr)
            copy_attrs(rds.attrs, d)
            info['copied'].append(dict(name=f'Cells/{q}/PartType0', dtype=arr.dtype.str, shape=list(arr.shape),
                                       bytes=int(arr.nbytes)))
        rds = rf['SubgridScheme/NamedColumns/XrayLuminosities']
        arr = np.asarray(cos.retry(lambda: rds[...], 'NamedColumns'))
        cos.add(arr.nbytes)
        if arr.dtype.kind == 'O':
            arr = np.asarray([v if isinstance(v, bytes) else str(v).encode() for v in arr.ravel()])
        d = out.require_group('SubgridScheme/NamedColumns').create_dataset('XrayLuminosities', data=arr)
        copy_attrs(rds.attrs, d)
        info['copied'].append(dict(name='SubgridScheme/NamedColumns/XrayLuminosities',
                                   values=[x.decode() if isinstance(x, bytes) else str(x) for x in arr.tolist()]))
        pg = out.require_group('PartType0')
        copy_attrs(rf['PartType0'].attrs, pg)
        for name in S.V2_FIELDS:
            rds = rf[f'PartType0/{name}']
            n = int(rds.shape[0])
            d = pg.create_dataset(name, shape=rds.shape, dtype=rds.dtype, fillvalue=FILL.get(name, 0),
                                  chunks=(min(S.HDF5_CHUNK, n),) + tuple(rds.shape[1:]))
            copy_attrs(rds.attrs, d)
            info['stubs'][name] = dict(dtype=np.dtype(rds.dtype).str, shape=list(rds.shape))
    part.replace(local)
    info['file_bytes'] = Path(local).stat().st_size
    info['sha256'] = S.sha256_file(local)
    return info


# ---------------------------------------------------------------------- setup
def hyper_counts(plan, snap):
    """VR1: per-file gas counts of a hypernova-particle output from its chunk-0 cell tables (as the runner tiles them)."""
    import h5py
    with h5py.File(plan.hyper_chunk(snap, 0), 'r') as c0:
        files = c0['Cells/Files/PartType0'][...]
        counts = c0['Cells/Counts/PartType0'][...]
        nfps = int(np.asarray(c0['Header'].attrs['NumFilesPerSnapshot']).reshape(-1)[0])
    return np.bincount(files, weights=counts, minlength=nfps).astype(np.int64)


def setup(plan, snap):
    cos = Cosma()
    st = plan.out_state(snap)
    st.mkdir(parents=True, exist_ok=True)
    rec_path = st/'cosma_setup.json'
    res = S.read_json(rec_path, {}) or {}
    pol = plan.policy(snap)
    res.update(utc_start=res.get('utc_start', S.utc()), server=cos.server, snapshot=snap, policy=pol)
    base = plan.cosma_snapdir(snap)
    lt = cos.listing(base)
    lcl = cos.listing(f'{base}/swift_snapshot_{snap:04d}')
    lc = lcl['files']
    lml = cos.listing(plan.cosma_memberdir(snap)) if f'membership_{snap:04d}' in lt['directories'] else dict(files={}, last_modified_ms={})
    lm = lml['files']
    n_chunks = len([k for k in lc if k.startswith(f'flamingo_{snap:04d}.') and k.endswith('.hdf5')])
    res['listing'] = dict(subdirs=lt['directories'], top_bytes=lt['files'].get(f'flamingo_{snap:04d}.hdf5'),
                          n_chunk_files=n_chunks, chunk_bytes={k: v for k, v in sorted(lc.items())},
                          chunk_total_bytes=int(sum(v or 0 for v in lc.values())),
                          membership_files=len(lm), membership_total_bytes=int(sum(v or 0 for v in lm.values())),
                          membership_bytes={k: v for k, v in sorted(lm.items())},                      # VR1
                          membership_last_modified_ms=dict(sorted(lml['last_modified_ms'].items())))    # VR1
    if pol['soap'] == 'cosma':                                                                           # VR1
        ls = cos.listing(plan.cosma_soapdir())
        name = f'halo_properties_{snap:04d}.hdf5'
        res['listing']['soap'] = dict(path=plan.cosma_soap(snap), bytes=ls['files'].get(name),
                                      last_modified_ms=ls['last_modified_ms'].get(name))
    S.write_json(rec_path, res)
    if not plan.cosma_particles(snap):                                                                   # VR1
        # hypernova particles: no COSMA top/stub; header and per-file gas counts from the hypernova files (read-only)
        import h5py
        with h5py.File(plan.hyper_top(snap), 'r') as f:
            h = f['Header'].attrs
            res['header'] = dict(redshift=float(np.asarray(h['Redshift']).reshape(-1)[0]),
                                 scale_factor=float(np.asarray(h['Scale-factor']).reshape(-1)[0]),
                                 n_files=int(np.asarray(h.get('NumFilesPerSnapshot', [1])).reshape(-1)[0]))
            tot = np.asarray(h['NumPart_Total'], dtype=np.int64)
            if 'NumPart_Total_HighWord' in h:
                tot = tot + (np.asarray(h['NumPart_Total_HighWord'], dtype=np.int64) << 32)
            res['header']['n_gas'] = int(tot[0])
            res['auxiliary_links'] = sorted(n for n in f['PartType0'] if 'auxiliary file' in f['PartType0'][n].attrs)
        per_file = hyper_counts(plan, snap)
        res['hypernova'] = dict(top=str(plan.hyper_top(snap)), top_bytes=plan.hyper_top(snap).stat().st_size,
                                n_chunk_files=len(list(plan.hyper_snapdir(snap).glob(f'flamingo_{snap:04d}.*.hdf5'))),
                                per_file_gas=per_file.tolist(), per_file_sum=int(per_file.sum()))
        res.update(utc_end=S.utc(), cosma_bytes_this_call=cos.bytes, cosma_wire_bytes_this_call=cos.wire(),
                   cosma_requests=cos.requests, **usage())
        res['setup_complete'] = True
        S.write_json(rec_path, res)
        S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='setup', snap=snap, bytes=cos.bytes, wire_bytes=cos.wire(),
                   requests=cos.requests)
        print(json.dumps(dict(snap=snap, particles='hypernova', z=res['header']['redshift'], aux=res['auxiliary_links'],
                              membership_files=len(lm))))
        return
    top = plan.cosma_top_original(snap)
    if not (top.exists() and res.get('top', {}).get('sha256') == S.sha256_file(top)):
        res['top'] = cos.download(plan.cosma_top(snap), top, lt['files'].get(f'flamingo_{snap:04d}.hdf5'))
    stub = plan.stub(snap)
    if not (stub.exists() and res.get('chunk0_stub', {}).get('sha256') == S.sha256_file(stub)):
        res['chunk0_stub'] = chunk0_stub(cos, plan.cosma_chunk(snap, 0), stub)
    import h5py
    with h5py.File(top, 'r') as f:
        h = f['Header'].attrs
        res['header'] = dict(redshift=float(np.asarray(h['Redshift']).reshape(-1)[0]),
                             scale_factor=float(np.asarray(h['Scale-factor']).reshape(-1)[0]),
                             n_files=int(np.asarray(h.get('NumFilesPerSnapshot', [1])).reshape(-1)[0]))
        tot = np.asarray(h['NumPart_Total'], dtype=np.int64)
        if 'NumPart_Total_HighWord' in h:
            tot = tot + (np.asarray(h['NumPart_Total_HighWord'], dtype=np.int64) << 32)
        res['header']['n_gas'] = int(tot[0])
        res['auxiliary_links'] = sorted(n for n in f['PartType0'] if 'auxiliary file' in f['PartType0'][n].attrs)
    res.update(utc_end=S.utc(), cosma_bytes_this_call=cos.bytes, cosma_wire_bytes_this_call=cos.wire(),
               cosma_requests=cos.requests, **usage())
    res['setup_complete'] = True
    S.write_json(rec_path, res)
    S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='setup', snap=snap, bytes=cos.bytes, wire_bytes=cos.wire(),
               requests=cos.requests)
    print(json.dumps(dict(snap=snap, top=res['top']['bytes'], stub=res['chunk0_stub']['file_bytes'],
                          n_chunk_files=n_chunks, z=res['header']['redshift'], aux=res['auxiliary_links'])))


# ---------------------------------------------------------------------- build
def parse_rows(text):
    if not text:
        return None
    out = []
    for part in text.split(','):
        a, b = part.split(':')
        out.append((int(a), int(b)))
    out.sort()
    for (a, b), (c, d) in zip(out, out[1:]):
        if c < b:
            raise ValueError('overlapping row ranges')
    return out


def expected_rows(plan, snap, f):
    """Gas particles of chunk f from the chunk-0 stub cell tables (the runner checks the same tiling)."""
    import h5py
    with h5py.File(plan.stub(snap), 'r') as s0:
        files = s0['Cells/Files/PartType0'][...]
        counts = s0['Cells/Counts/PartType0'][...]
    return int(counts[files == f].sum())


def build(plan, snap, f, rows):
    import h5py
    cos = Cosma()
    t0 = time.time()
    local = plan.chunk(snap, f)
    part = Path(str(local) + '.partial')
    rec_path = plan.replica_receipt(snap, f)
    if rec_path.exists() and local.exists() and S.read_json(rec_path, {}).get('file_bytes') == local.stat().st_size:
        print(json.dumps(dict(skip='replica exists', file=f)))
        return 0
    if not plan.cosma_particles(snap):                       # VR1
        raise ValueError(f'output {snap} takes its particles from hypernova: no replica build')
    free = S.free_gib(local.parent)
    n_exp = expected_rows(plan, snap, f)
    need_gib = n_exp*84/2**30
    if free - need_gib < float(plan['limits']['replica_min_free_gib']):          # VR1: replica disk (node-local)
        raise LocalError(f'free {free:.0f} GiB - replica {need_gib:.1f} GiB < floor')
    remote = plan.cosma_chunk(snap, f)
    rf = cos.open(remote)
    n_this = int(np.asarray(rf['Header'].attrs['NumPart_ThisFile']).reshape(-1)[0])
    if n_this != n_exp:
        raise LocalError(f'COSMA chunk {f} NumPart_ThisFile[0] {n_this} != stub cell tables {n_exp}')
    if rows and (rows[0][0] < 0 or rows[-1][1] > n_this):
        raise ValueError('row ranges outside the chunk')
    info = dict(snap=snap, file=f, remote=remote, local=str(local), utc_start=S.utc(), num_part_this_file=n_this,
                partial_rows=rows, datasets={}, streamed_rows=int(sum(b - a for a, b in rows)) if rows else n_this)
    try:
        local.parent.mkdir(parents=True, exist_ok=True)
        if part.exists():
            part.unlink()
        if f == 0:
            shutil.copyfile(plan.stub(snap), part)
            out = h5py.File(part, 'a')
        else:
            out = h5py.File(part, 'w')
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    items, dsets = [], {}
    with out:
        if f != 0:
            copy_attrs(rf['Header'].attrs, out.require_group('Header'))
            copy_attrs(rf['PartType0'].attrs, out.require_group('PartType0'))
        else:
            hdr = dict(rf['Header'].attrs)
            if int(np.asarray(hdr['NumPart_ThisFile']).reshape(-1)[0]) != n_this:
                raise LocalError('stub header mismatch')
        for name in S.V2_FIELDS:
            rds = rf[f'PartType0/{name}']
            if int(rds.shape[0]) != n_this:
                raise LocalError(f'{name} rows {rds.shape[0]} != {n_this}')
            if f == 0:
                d = out[f'PartType0/{name}']
                if d.shape != tuple(rds.shape) or d.dtype != rds.dtype:
                    raise LocalError(f'stub {name} {d.shape} {d.dtype} != COSMA {rds.shape} {rds.dtype}')
            else:
                d = out['PartType0'].create_dataset(name, shape=rds.shape, dtype=rds.dtype, fillvalue=FILL.get(name, 0),
                                                    chunks=(min(S.HDF5_CHUNK, n_this),) + tuple(rds.shape[1:]))
                copy_attrs(rds.attrs, d)
            dsets[f'PartType0/{name}'] = d
            info['datasets'][name] = dict(dtype=np.dtype(rds.dtype).str, shape=list(rds.shape),
                                          decoded_bytes=int(np.prod(rds.shape))*np.dtype(rds.dtype).itemsize)
            for a, b in (rows or [(0, n_this)]):
                items += [(f'PartType0/{name}', x, min(x + S.ROWS_PER_REQUEST, b)) for x in range(a, b, S.ROWS_PER_REQUEST)]

        def consume(name, a, b, buf):
            dsets[name][a:b] = buf
        info['transfer'] = fetch_all(cos, plan, remote, items, consume, int(plan['limits']['streams_per_build']),
                                     f'{snap:04d}.{f}')
    info['window_check'] = window_check(cos, remote, part, [f'PartType0/{n}' for n in S.V2_FIELDS], rows,
                                        20261125 + 1000*snap + f)
    if not info['window_check']['passed']:
        raise CosmaError('window check: streamed bytes differ from a fresh read')
    try:
        info['file_bytes'] = part.stat().st_size
        info['sha256'] = S.sha256_file(part)
        part.replace(local)
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    info.update(utc_end=S.utc(), wall_s=time.time() - t0, cosma_bytes=cos.bytes, cosma_wire_bytes=cos.wire(),
                cosma_requests=cos.requests,
                raw_particles='gas-only replica; deleted with a receipt after extraction + grid + verification', **usage())
    try:
        S.write_json(rec_path, info)
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='build', snap=snap, file=f, bytes=cos.bytes,
               wire_bytes=cos.wire(), requests=cos.requests, wall_s=info['wall_s'])
    print(json.dumps(dict(file=f, bytes=cos.bytes, MB_s=round(info['transfer']['MB_per_s'], 1),
                          window_check=info['window_check']['passed'], file_bytes=info['file_bytes'])))
    return 0


# ---------------------------------------------------------------------- VR1: whole-file staging (membership, SOAP)
def per_file_counts(plan, snap):
    """Gas particles per chunk file: COSMA-particle outputs from the chunk-0 stub cell tables, hypernova-particle outputs
    from the hypernova chunk-0 cell tables (recorded by setup)."""
    if plan.cosma_particles(snap):
        import h5py
        with h5py.File(plan.stub(snap), 'r') as s0:
            files = s0['Cells/Files/PartType0'][...]
            counts = s0['Cells/Counts/PartType0'][...]
            nfps = int(np.asarray(s0['Header'].attrs['NumFilesPerSnapshot']).reshape(-1)[0])
        return np.bincount(files, weights=counts, minlength=nfps).astype(np.int64)
    cs = S.read_json(plan.out_state(snap)/'cosma_setup.json') or {}
    return np.asarray(cs['hypernova']['per_file_gas'], dtype=np.int64)


def _unlink(path):
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        raise LocalError(repr(exc)) from exc


def download_one(cos, plan, remote, local, expected, mtime_ms, what):
    """GET <server>/download/<remote> on its own HTTP session inside one COSMA stream slot: Content-Length must equal the
    listing size; sha256 while writing <local>.partial; fsync; mtime := COSMA last_modified. Retried (5 attempts, no resume:
    a failed attempt restarts from byte 0). Returns the record; the caller verifies and renames."""
    local = Path(local)
    part = local.with_name(local.name + '.partial')
    url = f'{cos.server}/download/{remote}'
    n_slots = int(plan['limits']['n_slots'])
    t0, w0 = time.time(), S.wire_total()

    def get():
        conn = cos.new_conn()
        digest, got = hashlib.sha256(), 0
        try:
            slot_ctx = S.stream_slot(plan.slot_dir, n_slots, what)
            slot_ctx.__enter__()
        except S.SlotError as exc:
            raise LocalError(repr(exc)) from exc
        try:
            with conn.session.get(url, stream=True, headers={'Accept-Encoding': 'identity'}, timeout=(30, 300)) as r:
                r.raise_for_status()
                length = int(r.headers.get('Content-Length', -1))
                enc = r.headers.get('Content-Encoding')
                if enc:
                    raise ValueError(f'unexpected Content-Encoding {enc}')
                if expected is not None and length != expected:
                    raise ValueError(f'Content-Length {length} != listing {expected}')
                try:
                    fh = part.open('wb')
                except OSError as exc:
                    raise LocalError(repr(exc)) from exc
                with fh:
                    for block in r.raw.stream(8*2**20, decode_content=False):
                        fh.write(block)
                        digest.update(block)
                        got += len(block)
                    fh.flush()
                    os.fsync(fh.fileno())
        finally:
            try:
                slot_ctx.__exit__(None, None, None)
            except Exception:  # noqa: BLE001  (releasing a slot never fails a request)
                pass
        cos.add(got)
        if expected is not None and got != expected:
            raise ValueError(f'received {got} != {expected}')
        return digest.hexdigest(), got
    for k in range(5):          # local failures are never retried here (exit 3); COSMA failures 5 times, then exit 2
        try:
            digest, got = get()
            break
        except LocalError:
            _unlink(part)
            raise
        except Exception as exc:  # noqa: BLE001
            _unlink(part)
            if k == 4:
                raise CosmaError(f'{url}: {exc!r}'[:500]) from exc
            print(json.dumps(dict(retry=url, attempt=k + 1, error=repr(exc)[:200])), flush=True)
            time.sleep(min(120, 10*2**k))
    if mtime_ms:
        os.utime(part, (time.time(), int(mtime_ms)/1000.))
    return dict(remote=remote, url=url, local=str(local), partial=str(part), bytes=got, sha256=digest,
                mtime=int(part.stat().st_mtime), cosma_last_modified_ms=mtime_ms, wall_s=round(time.time() - t0, 2),
                MB_per_s=round(got/1e6/max(1e-9, time.time() - t0), 1), wire_bytes_this_file=S.wire_total() - w0)


def windows_equal(cos, remote, local, names, seed, width=4096, k=3):
    """k seeded windows per dataset, local file (h5py) vs an independent hdfstream read on a fresh session: byte-identical."""
    import h5py
    rf = cos.open(remote, cos.new_conn())
    rng = np.random.default_rng(seed)
    res = {}
    with h5py.File(local, 'r') as f:
        for name in names:
            n = int(f[name].shape[0])
            starts = sorted(set(int(x) for x in rng.integers(0, max(1, n - width), size=k)))
            spans = [(a, min(n, a + width)) for a in starts] + [(max(0, n - 16), n)]
            ok = []
            for a, b in spans:
                r = cos.read(rf[name], a, b)
                m = f[name][a:b]
                ok.append(bool(r.dtype == m.dtype and r.shape == m.shape and r.tobytes() == m.tobytes()))
            res[name] = dict(n=n, windows=spans, identical=ok)
    return dict(passed=all(all(v['identical']) for v in res.values()), per_dataset=res)


def stage_membership(plan, snap, files=None):
    """The HBT membership files of output snap, whole, into the mirror (all of them before preflight; the runner identity
    records size and mtime of every file). Verified per file: Content-Length, sha256, h5py open, PartType0/GroupNr_bound rows
    = gas particles of chunk i (cell tables), 3 windows + last 16 rows identical to an independent hdfstream read."""
    import h5py
    pol = plan.policy(snap)
    if pol['membership'] != 'cosma':
        raise ValueError(f'membership policy {pol["membership"]}: nothing to download')
    cs = S.read_json(plan.out_state(snap)/'cosma_setup.json') or {}
    if not cs.get('setup_complete'):
        raise LocalError('run s1_cosma.py setup first (listings, per-file gas counts)')
    sizes = cs['listing']['membership_bytes']
    mtimes = cs['listing']['membership_last_modified_ms']
    counts = per_file_counts(plan, snap)
    n = len(counts)
    if len(sizes) != n:
        raise CosmaError(f'COSMA lists {len(sizes)} membership files, the output has {n} chunk files')
    md = plan.membdir(snap)
    try:
        md.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    rec_path = plan.membership_receipt(snap)
    rec = S.read_json(rec_path, {}) or {}
    rec.setdefault('files', {})
    rec.update(snapshot=snap, utc_start=rec.get('utc_start', S.utc()), n_files=n, cosma_dir=plan.cosma_memberdir(snap),
               mirror_dir=str(md), rule='whole file (exact bytes); mtime := COSMA last_modified')
    todo = []
    for i in (files if files is not None else range(n)):
        name = f'membership_{snap:04d}.{i}.hdf5'
        local = md/name
        old = rec['files'].get(str(i)) or {}
        if local.exists() and old.get('verified') and old.get('bytes') == local.stat().st_size \
                and old.get('mtime') == int(local.stat().st_mtime):
            continue
        todo.append((i, name, local))
    cos = Cosma()
    t0 = time.time()
    free = S.free_gib(md)
    need = sum(int(sizes[name]) for _, name, _ in todo)/2**30
    if free - need < float(plan['limits'].get('stage_min_free_gib', 100)):
        raise LocalError(f'free {free:.0f} GiB - membership {need:.1f} GiB < floor')
    from concurrent.futures import ThreadPoolExecutor
    streams = max(1, int(plan['limits'].get('streams_per_stage', plan['limits']['streams_per_build'])))

    def one(item):
        i, name, local = item
        d = download_one(cos, plan, plan.cosma_member(snap, i), local, int(sizes[name]), mtimes.get(name),
                         f'{snap:04d} membership {i}')
        part = Path(d['partial'])
        with h5py.File(part, 'r') as m:
            ds = m['PartType0/GroupNr_bound']
            d.update(rows=int(ds.shape[0]), dtype=str(ds.dtype), expected_rows=int(counts[i]))
        d['windows'] = windows_equal(cos, plan.cosma_member(snap, i), part, ['PartType0/GroupNr_bound'], 20261202 + 1000*snap + i)
        d['verified'] = bool(d['rows'] == d['expected_rows'] and d['windows']['passed'])
        if not d['verified']:
            try:
                part.unlink()
            except OSError:
                pass
            raise CosmaError(f'membership {i}: rows {d["rows"]} vs {d["expected_rows"]} or windows differ')
        try:
            part.replace(local)
        except OSError as exc:
            raise LocalError(repr(exc)) from exc
        d['mtime_after_rename'] = int(local.stat().st_mtime)
        return i, d
    errors = []
    with ThreadPoolExecutor(max_workers=streams) as pool:
        for fut in [pool.submit(one, it) for it in todo]:
            try:
                i, d = fut.result()
                rec['files'][str(i)] = d
                S.write_json(rec_path, rec)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
    ok = [rec['files'].get(str(i), {}).get('verified') for i in range(n)]
    rec.update(utc_end=S.utc(), all_verified=all(ok), n_verified=int(sum(bool(x) for x in ok)),
               total_bytes=int(sum(v.get('bytes', 0) for v in rec['files'].values())),
               this_call=dict(files=len(todo), cosma_bytes=cos.bytes, wire_bytes=cos.wire(), wall_s=round(time.time() - t0, 1),
                              MB_per_s=round(cos.bytes/1e6/max(1e-9, time.time() - t0), 1), streams=streams), **usage())
    S.write_json(rec_path, rec)
    S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='membership', snap=snap, files=len(todo), bytes=cos.bytes,
               wire_bytes=cos.wire(), requests=cos.requests, wall_s=round(time.time() - t0, 1))
    print(json.dumps(dict(snap=snap, files=len(todo), all_verified=rec['all_verified'], bytes=cos.bytes,
                          MB_s=rec['this_call']['MB_per_s'], errors=[repr(e)[:200] for e in errors])))
    if errors:
        local = [e for e in errors if isinstance(e, (LocalError, OSError))]
        raise (local[0] if local else errors[0] if isinstance(errors[0], CosmaError) else CosmaError(repr(errors[0])))
    if not rec['all_verified']:
        raise CosmaError('membership not complete')
    return 0


def stage_soap(plan, snap):
    """SOAP-HBT catalogue of output snap, whole, into the mirror (policy soap = cosma). Verified: Content-Length, sha256,
    h5py open, Header Redshift/NumSubhalos_Total and 3 windows of 4 catalogue columns identical to hdfstream reads."""
    import h5py
    if plan.policy(snap)['soap'] != 'cosma':
        raise ValueError('soap policy is hypernova: nothing to download')
    cs = S.read_json(plan.out_state(snap)/'cosma_setup.json') or {}
    li = (cs.get('listing') or {}).get('soap')
    if not li or not li.get('bytes'):
        raise LocalError('run s1_cosma.py setup first (SOAP listing)')
    local = plan.soap(snap)
    rec_path = plan.soap_receipt(snap)
    old = S.read_json(rec_path, {}) or {}
    if local.exists() and not local.is_symlink() and old.get('verified') and old.get('bytes') == local.stat().st_size:
        print(json.dumps(dict(skip='SOAP present and verified', snap=snap)))
        return 0
    try:
        local.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    if S.free_gib(local.parent) - li['bytes']/2**30 < float(plan['limits'].get('stage_min_free_gib', 100)):
        raise LocalError('not enough free disk for the SOAP file')
    cos = Cosma()
    t0 = time.time()
    d = download_one(cos, plan, plan.cosma_soap(snap), local, int(li['bytes']), li.get('last_modified_ms'), f'{snap:04d} soap')
    part = Path(d['partial'])
    cols = ['InputHalos/HaloCatalogueIndex', 'InputHalos/IsCentral', 'SO/200_crit/TotalMass', 'SO/200_crit/SORadius']
    rf = cos.open(plan.cosma_soap(snap), cos.new_conn())
    with h5py.File(part, 'r') as f:
        hl = {k: np.asarray(f['Header'].attrs[k]).tolist() for k in ('Redshift', 'NumSubhalos_Total') if k in f['Header'].attrs}
    hr = {k: np.asarray(v).tolist() for k, v in dict(rf['Header'].attrs).items() if k in hl}
    d['header_local'], d['header_remote'] = hl, hr
    d['windows'] = windows_equal(cos, plan.cosma_soap(snap), part, cols, 20261203 + snap)
    d['verified'] = bool(hl == hr and hl and d['windows']['passed'])
    if not d['verified']:
        part.unlink()
        raise CosmaError('SOAP verification failed')
    try:
        part.replace(local)
    except OSError as exc:
        raise LocalError(repr(exc)) from exc
    d.update(snapshot=snap, utc_end=S.utc(), mtime_after_rename=int(local.stat().st_mtime), cosma_bytes=cos.bytes,
             wire_bytes=cos.wire(), **usage())
    S.write_json(rec_path, d)
    S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='soap', snap=snap, bytes=cos.bytes, wire_bytes=cos.wire(),
               requests=cos.requests, wall_s=round(time.time() - t0, 1))
    print(json.dumps(dict(snap=snap, soap_bytes=d['bytes'], verified=True, MB_s=d['MB_per_s'])))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['setup', 'setup-all', 'build', 'membership', 'soap'])
    ap.add_argument('--plan', required=True)
    ap.add_argument('--snap', type=int)
    ap.add_argument('--file', type=int)
    ap.add_argument('--rows')
    ap.add_argument('--files', type=int, nargs='+')
    args = ap.parse_args()
    S.set_low_priority()
    plan = S.Plan(args.plan)
    if not S.on_host():
        print(f'refused: COSMA streams run on the plan host {plan["host"]} only (slot pool on its local /tmp)')
        return 4
    S.install_wire_counter()        # VR1: every TLS byte this process receives goes into the ledger (process_total line)
    t_start = time.time()
    try:
        return _run(plan, args)
    finally:
        S.log_line(plan.receipts/'cosma_ledger.jsonl', kind='process_total', mode=args.mode, snap=args.snap,
                   file=args.file, wire_bytes=S.wire_total(), seconds=round(time.time() - t_start, 1))


def _run(plan, args):
    try:
        if args.mode == 'setup':
            setup(plan, args.snap)
            return 0
        if args.mode == 'setup-all':
            for s in plan.outputs:
                setup(plan, s)
            return 0
        if args.mode == 'membership':
            return stage_membership(plan, args.snap, args.files)
        if args.mode == 'soap':
            return stage_soap(plan, args.snap)
        return build(plan, args.snap, args.file, parse_rows(args.rows))
    except CosmaError as exc:
        print(json.dumps(dict(error='cosma', detail=str(exc)[:500])), flush=True)
        S.log_line(plan.logs/'builds.jsonl', snap=args.snap, file=args.file, error='cosma', detail=str(exc)[:500])
        return S.EXIT_COSMA
    except (LocalError, S.SlotError, OSError) as exc:
        print(json.dumps(dict(error='local', detail=repr(exc)[:500])), flush=True)
        S.log_line(plan.logs/'builds.jsonl', snap=args.snap, file=args.file, error='local', detail=repr(exc)[:500])
        return S.EXIT_LOCAL
    except Exception as exc:  # noqa: BLE001
        try:
            print(traceback.format_exc()[-1500:], flush=True)
        except OSError:
            pass
        detail = repr(exc)[:500]
        S.log_line(plan.logs/'builds.jsonl', snap=args.snap, file=args.file, error='other', detail=detail)
        return S.EXIT_COSMA if 'hdfstream' in detail or 'HTTP' in detail else S.EXIT_LOCAL


if __name__ == '__main__':
    try:
        import hdfstream  # noqa: F401
    except ImportError:
        os.execv(S.PROBE_PY, [S.PROBE_PY, '-B', __file__] + sys.argv[1:])
    sys.exit(main())
