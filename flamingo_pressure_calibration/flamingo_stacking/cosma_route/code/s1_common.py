"""VR1 generalisation (BB VR1_fgas8_leukermeer_route, 2026-12-02) of the ST1 stage-1 route: any FLAMINGO L1 run (plan keys
`run`, `cosma_run`, `hypernova_run_root`), any host (plan key `host`; locks and COSMA slots on that host's local /tmp),
per-output source policy (plan key `policy`: particles from hypernova symlinks or COSMA gas-only replicas, SOAP from a
hypernova symlink or a COSMA whole-file download, membership always a COSMA whole-file download). Changes against the ST1
copy: host guard (SLOT_HOST/on_maas -> set_host/on_host), Plan paths for the policies, machine-derived admission numbers
(guarded_run rule), a wire-byte counter for the COSMA ledgers and a busy-process count for the booking cap.

Stage 1 of the L1_m9 v2 campaign (outputs 0075, 0027, 0017 streamed from COSMA): shared paths, guards, receipts and
the cross-process COSMA stream-slot pool. Imported by both venvs (probe venv: hdfstream; production venv: the runner),
so it imports nothing from the runner and nothing outside the standard library + numpy at module level.

The stage-1 plan file (stage1.json, see STAGE1_PLAN.md) holds every path and limit; nothing here is campaign-specific
except the defaults below. Lessons kept from AW hbt_cosma (README, Revisions 3-4b):
  * flock files (supervisor lock, COSMA stream slots) live on host-LOCAL /tmp (maas in ST1), never on NFS (/net/schelde): an NFS lock
    file that returned EIO on close() stalled AW for 10.7 h;
  * releasing a slot never fails a request; logging is best effort and never changes a task's outcome;
  * local failures (exit 3) are separated from COSMA failures (exit 2) so an NFS or disk problem is never taken for a
    COSMA outage.
"""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import time

EXIT_COSMA = 2          # a COSMA/HTTP failure after retries (counts towards an outage streak)
EXIT_LOCAL = 3          # a local failure on the host (disk, NFS write, slot pool): never an outage
EXIT_LOCKED = 5         # another supervisor holds the lock
EXIT_TEMPFAIL = 75      # admission refused before work started (retry later, no attempt used)

PROBE_PY = '/net/schelde/data2/nagainis/HalfDome_runtime/AW_cosma_probe_20261101/venv/bin/python'   # hdfstream 0.0.28
PROD_PY = '/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python'
_HOST = [None]                    # VR1: the plan's host (set by Plan); locks and COSMA slots live on its local /tmp
ROWS_PER_REQUEST = 2**21          # AW / G1: 2^21-row requests aligned to the 2^20-row SWIFT HDF5 chunks
HDF5_CHUNK = 2**20
V2_FIELDS = ('Coordinates', 'SmoothingLengths', 'Masses', 'Densities', 'ComptonYParameters', 'ElectronNumberDensities',
             'Temperatures', 'LastAGNFeedbackScaleFactors', 'XrayLuminosities', 'StarFormationRates')   # G1 read list


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def stamp():
    return time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())


def sha256_file(path, block=8*2**20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def _default(v):
    try:
        import numpy as np
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
    except ImportError:
        pass
    if isinstance(v, bytes):
        return v.decode(errors='replace')
    if isinstance(v, (set, tuple)):
        return list(v)
    if isinstance(v, Path):
        return str(v)
    return str(v)


def write_json(path, value, attempts=3):
    """Atomic write (tmp + rename). NFS writes are retried; the last error is raised (callers decide)."""
    path = Path(path)
    for k in range(attempts):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
            tmp.write_text(json.dumps(value, indent=1, default=_default))
            tmp.replace(path)
            return
        except OSError:
            if k == attempts - 1:
                raise
            time.sleep(2*(k + 1))


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def log_line(path, **fields):
    """Best effort: a failing log write never changes an outcome (AW Revision 4b)."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'a') as f:
            rec = dict(utc=utc(), pid=os.getpid())
            rec.update(fields)
            f.write(json.dumps(rec, default=_default) + '\n')
    except OSError:
        pass


# ------------------------------------------------------------------ plan file
class Plan:
    """stage1.json (paths, outputs, limits). Derived paths below; every key is documented in STAGE1_PLAN.md."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.d = json.loads(self.path.read_text())
        d = self.d
        set_host(d['host'])                                   # VR1: host guard for locks and COSMA slots
        self.root = Path(d['runtime_root'])
        self.mirror = Path(d['mirror_root'])
        self.run = d['run']
        self.runner = Path(d['runner_dir'])
        self.runner_config = Path(d['runner_config'])
        self.outputs = [int(s) for s in d['outputs']]
        self.lock_dir = Path(d['lock_dir'])
        self.slot_dir = Path(d.get('slot_dir') or Path(d['lock_dir'])/'slots')   # shared by every COSMA stream of ours
        self.state = self.root/'state'
        self.receipts = self.root/'receipts'
        self.logs = self.root/'logs'
        self.dry = d.get('dry_run')

    def __getitem__(self, k):
        return self.d[k]

    def get(self, k, default=None):
        return self.d.get(k, default)

    # VR1: per-output source policy {particles: hypernova|cosma, soap: hypernova|cosma, membership: cosma|link:<dir>}
    def policy(self, s):
        pol = dict(self.d.get('policy_default') or {})
        pol.update((self.d.get('policy') or {}).get(str(s)) or {})
        for k, allowed in (('particles', ('hypernova', 'cosma')), ('soap', ('hypernova', 'cosma'))):
            if pol.get(k) not in allowed:
                raise ValueError(f'plan policy {s}: {k}={pol.get(k)!r} not in {allowed}')
        if not (pol.get('membership') == 'cosma' or str(pol.get('membership', '')).startswith('link:/')):
            raise ValueError(f'plan policy {s}: membership must be cosma or link:<absolute dir> (gates only)')
        return pol

    def cosma_particles(self, s):
        return self.policy(s)['particles'] == 'cosma'

    # mirror (the runner's data_root). COSMA-particle outputs: COSMA layout (v2 top + swift_snapshot_SSSS/, a symlink to the
    # replica directory on node-local disk); hypernova-particle outputs: flat layout with symlinks to the hypernova top and
    # chunk files (the legacy reader tries <dir>/<stem>.<i>.hdf5 first, then swift_snapshot_SSSS/)
    def snapdir(self, s):
        return self.mirror/self.run/'snapshots'/f'flamingo_{s:04d}'

    def top(self, s):
        return self.snapdir(s)/f'flamingo_{s:04d}.hdf5'

    def chunk(self, s, f):
        if not self.cosma_particles(s):
            return self.snapdir(s)/f'flamingo_{s:04d}.{f}.hdf5'
        return self.snapdir(s)/f'swift_snapshot_{s:04d}'/f'flamingo_{s:04d}.{f}.hdf5'

    def replica_dir(self, s):
        """Node-local directory that holds the chunk-0 stub and the gas-only replicas of output s (swift_snapshot_SSSS
        in the mirror is a symlink to it)."""
        return Path(self.d['replica_root'])/f'{s:04d}'

    def hyper_snapdir(self, s):
        return Path(self.d['hypernova_run_root'])/'snapshots'/f'flamingo_{s:04d}'

    def hyper_top(self, s):
        return self.hyper_snapdir(s)/f'flamingo_{s:04d}.hdf5'

    def hyper_chunk(self, s, f):
        return self.hyper_snapdir(s)/f'flamingo_{s:04d}.{f}.hdf5'

    def soap(self, s):
        return self.mirror/self.run/'SOAP-HBT'/f'halo_properties_{s:04d}.hdf5'

    def membdir(self, s):
        return self.mirror/self.run/'SOAP-HBT'/f'membership_{s:04d}'

    def hyper_soap(self, s):
        return Path(self.d['hypernova_run_root'])/'SOAP-HBT'/f'halo_properties_{s:04d}.hdf5'

    def member(self, s, f):
        return self.membdir(s)/f'membership_{s:04d}.{f}.hdf5'

    # COSMA paths (hdfstream, read-only)
    def cosma_snapdir(self, s):
        return f"{self.d['cosma_run']}/snapshots/flamingo_{s:04d}"

    def cosma_top(self, s):
        return f'{self.cosma_snapdir(s)}/flamingo_{s:04d}.hdf5'

    def cosma_chunk(self, s, f):
        return f'{self.cosma_snapdir(s)}/swift_snapshot_{s:04d}/flamingo_{s:04d}.{f}.hdf5'

    def cosma_memberdir(self, s):
        return f'{self.cosma_snapdir(s)}/membership_{s:04d}'

    def cosma_member(self, s, f):
        return f'{self.cosma_memberdir(s)}/membership_{s:04d}.{f}.hdf5'

    def cosma_soapdir(self):
        return f"{self.d['cosma_run']}/SOAP-HBT"

    def cosma_soap(self, s):
        return f'{self.cosma_soapdir()}/halo_properties_{s:04d}.hdf5'

    # state and receipts
    def out_state(self, s):
        return self.state/f'{s:04d}'

    def stub(self, s):
        return self.out_state(s)/'chunk0_stub.hdf5'

    def cosma_top_original(self, s):
        return self.out_state(s)/'cosma_top_original.hdf5'

    def replica_receipt(self, s, f):
        return self.receipts/'replica'/f'{s:04d}_{f:03d}.json'

    def task_receipt(self, s, f):
        return self.receipts/'tasks'/f'{s:04d}_{f:03d}.json'

    def verify_receipt(self, s, f):
        return self.receipts/'verify'/f'{s:04d}_{f:03d}.json'

    def deletion_receipt(self, s, f):
        return self.receipts/'deletion'/f'{s:04d}_{f:03d}.json'

    def setup_receipt(self, s):
        return self.receipts/'setup'/f'{s:04d}.json'

    def membership_receipt(self, s):
        return self.receipts/'membership'/f'{s:04d}.json'

    def soap_receipt(self, s):
        return self.receipts/'soap'/f'{s:04d}.json'

    def inputs_deletion_receipt(self, s):
        return self.receipts/'deletion'/f'{s:04d}_inputs.json'


# ------------------------------------------------------------------ host, load, memory, disk
def mem_available_gib():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])/2**20
    raise RuntimeError('MemAvailable missing')


def load1():
    return os.getloadavg()[0]


def free_path(path):
    """The path itself or its nearest existing ancestor (free space of a folder not created yet)."""
    p = Path(path)
    while not p.exists():
        p = p.parent
    return p


def free_gib(path):
    return shutil.disk_usage(free_path(path)).free/2**30


def mem_total_gib():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemTotal:'):
                return int(line.split()[1])/2**20
    raise RuntimeError('MemTotal missing')


def machine_floor_gib():
    """guarded_run.py machine floor: max(5 GiB, 0.12 x MemTotal) (maas 22.4 GiB, leukermeer 60.3 GiB)."""
    return max(5.0, .12*mem_total_gib())


def machine_load_max():
    """guarded_run.py start refusal: 1-min load >= 0.75 x cpu_count (maas 36, leukermeer 96)."""
    return .75*os.cpu_count()


def set_host(name):
    _HOST[0] = str(name)


def on_host(name=None):
    """True on the plan's host (short host name; e.g. 'leukermeer' for leukermeer.strw.leidenuniv.nl)."""
    want = name or _HOST[0]
    return bool(want) and socket.gethostname().split('.')[0] == str(want).split('.')[0]


def set_low_priority():
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    try:
        import psutil
        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception:  # noqa: BLE001
        pass


def child_env(extra=None):
    env = os.environ.copy()
    env.update({k: '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
                                 'NUMEXPR_NUM_THREADS')})
    env.update(PYTHONDONTWRITEBYTECODE='1', HDF5_USE_FILE_LOCKING='FALSE', MPLBACKEND='Agg')
    if extra:
        env.update(extra)
    return env


# VR1: processes of ours that only wait (supervisor, status writer, task wrappers, guards, lane drivers, shells); every
# other python process of ours counts as busy for the booking cap (plan limits.max_busy_procs)
IDLE_MARKERS = ('s1_supervisor.py', 'st1_status_writer.py', 's1_task.py', 'guarded_run.py', 'lane_driver.py')


def busy_procs():
    """Number of busy python processes of this user (all of ours except the waiting wrappers in IDLE_MARKERS)."""
    return sum(1 for p in our_processes() if not any(m in ' '.join(p.info['cmdline'] or []) for m in IDLE_MARKERS))


# VR1: wire-byte counter for the COSMA ledgers (every byte received on this process's TLS sockets: HTTP headers, chunk
# framing and bodies after TLS decryption, before any Content-Encoding decoding; thread-safe)
_WIRE = [0, False]
_WIRE_LOCK = None


def install_wire_counter():
    global _WIRE_LOCK
    if _WIRE[1]:
        return
    import ssl
    import threading
    _WIRE_LOCK = threading.Lock()
    orig_recv_into, orig_recv = ssl.SSLSocket.recv_into, ssl.SSLSocket.recv

    def recv_into(self, buffer, nbytes=0, flags=0):
        n = orig_recv_into(self, buffer, nbytes, flags)
        with _WIRE_LOCK:
            _WIRE[0] += n or 0
        return n

    def recv(self, buflen=1024, flags=0):
        b = orig_recv(self, buflen, flags)
        with _WIRE_LOCK:
            _WIRE[0] += len(b or b'')
        return b
    ssl.SSLSocket.recv_into, ssl.SSLSocket.recv = recv_into, recv
    _WIRE[1] = True


def wire_total():
    return _WIRE[0]


def our_processes(markers=None):
    """Busy python processes of this user (psutil). With markers: only those whose command line contains one of them."""
    import psutil
    me, out = os.getuid(), []
    for p in psutil.process_iter(['pid', 'uids', 'cmdline', 'cpu_times', 'create_time', 'name']):
        try:
            if p.info['uids'].real != me:
                continue
            cmd = ' '.join(p.info['cmdline'] or [])
            if 'python' not in (p.info['name'] or '') and 'python' not in cmd.split(' ')[0]:
                continue
            if markers and not any(m in cmd for m in markers):
                continue
            out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def rss_gib(procs):
    tot = 0
    for p in procs:
        try:
            tot += p.memory_info().rss
        except Exception:  # noqa: BLE001
            pass
    return tot/2**30


# ------------------------------------------------------------------ locks (host-local /tmp, flock)
class LockHeld(RuntimeError):
    pass


def own_dir(path):
    """Our own 0700 directory on the plan host's local /tmp (refused elsewhere: a flock pool on another host's /tmp bounds
    nothing)."""
    path = Path(path)
    if not str(path).startswith('/tmp/'):
        raise RuntimeError(f'lock directory {path} must be on host-local /tmp (AW lesson: no lock files on NFS)')
    if not on_host():
        raise RuntimeError(f'locks live on {_HOST[0]}; refusing on {socket.gethostname()}')
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise RuntimeError(f'{path} is not our own directory')
    return path


@contextlib.contextmanager
def exclusive(lock_dir, name, what='', wait_s=0.0):
    """Single-instance lock (non-blocking, retried for wait_s seconds: a supervisor's momentary probe of a task lock must
    not make a starting task give up). Raises LockHeld if another live process holds it."""
    folder = own_dir(lock_dir)
    fd = os.open(folder/f'{name}.lock', os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.time() + wait_s
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = False
            break
        except BlockingIOError:
            if time.time() >= deadline:
                held = True
                break
            time.sleep(0.2)
    if held:
        try:
            holder = os.pread(fd, 400, 0).decode(errors='replace')
        except OSError:
            holder = '?'
        os.close(fd)
        raise LockHeld(f'{name} lock held: {holder}')
    try:
        try:
            os.ftruncate(fd, 0)
            os.write(fd, json.dumps(dict(pid=os.getpid(), what=what, since=utc())).encode())
        except OSError:
            pass
        yield
    finally:
        try:
            os.close(fd)        # closing drops the flock even if close reports an error
        except OSError:
            pass


class SlotError(RuntimeError):
    """A local failure of the slot pool (not COSMA)."""


_BAD = set()


def _acquire_slot(folder, n, what):
    for k in range(n):
        if k in _BAD:
            continue
        path = folder/f'slot{k}.lock'
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            _BAD.add(k)
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                os.close(fd)
            except OSError:
                pass
            continue
        except OSError:
            _BAD.add(k)
            try:
                os.close(fd)
            except OSError:
                pass
            continue
        try:
            os.ftruncate(fd, 0)
            os.write(fd, json.dumps(dict(pid=os.getpid(), what=what, since=utc())).encode())
        except OSError:
            pass
        return fd, k
    if len(_BAD) >= n:
        raise SlotError(f'no usable COSMA stream slot in {folder}')
    return None


@contextlib.contextmanager
def stream_slot(slot_dir, n_slots, what, poll_s=1.0, timeout_s=3600):
    """Hold one of n_slots flock slots (folder slot_dir) for the duration of one COSMA request (AW cap: 4 concurrent
    streams over all our processes)."""
    try:
        folder = own_dir(Path(slot_dir))
    except (OSError, RuntimeError) as exc:
        raise SlotError(repr(exc)) from exc
    t0 = time.time()
    while True:
        got = _acquire_slot(folder, n_slots, what)
        if got:
            break
        if time.time() - t0 > timeout_s:
            raise SlotError('no free COSMA stream slot within the timeout')
        time.sleep(poll_s)
    fd, k = got
    try:
        yield k
    finally:
        try:
            os.close(fd)        # never raises into the request (AW Revision 4)
        except OSError:
            pass


def slot_holders(slot_dir, n_slots):
    out = []
    folder = Path(slot_dir)
    for k in range(n_slots):
        path = folder/f'slot{k}.lock'
        if not path.exists():
            out.append([k, None])
            continue
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            out.append([k, None])
        except BlockingIOError:
            out.append([k, os.pread(fd, 400, 0).decode(errors='replace')])
        finally:
            os.close(fd)
    return out
