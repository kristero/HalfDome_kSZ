"""Shared helpers of the fast exact serial-stage tools (BB F1_fast_merge_prepare, 2026-11-26; NEW file, no runner
module is edited).

The fast tools (fastmerge_v2.py, prepare_parallel_v2.py, conservation_fast_v2.py, CLI fast_tools_cli.py) reproduce the
statements of four runner functions with block I/O and several processes:

  pipeline.merge                      -> fastmerge_v2.fast_merge          (merge + SOAP aperture gate)
  prepare_inputs.make_basis           -> prepare_parallel_v2.parallel_basis (then the UNCHANGED prepare_inputs.prepare)
  cleanup_checkpoints.clean(verify_only=True), .totals -> conservation_fast_v2.fast_conservation

They are exact only for the function texts they were validated against. check_runner() therefore hashes the source text
(Python ast segment) of every reproduced function in the runner that is about to be imported, and refuses to run when one
differs from VALIDATED_SOURCES (the S5_schema5 runner, receipt runner_s5_schema5_20261126T061928Z.sha256). Functions that
the tools only CALL (identity, sha, output, write_json, guard, load_config, prepare, totals in the workers) are used from
the runner as they are.
"""
import ast
import hashlib
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL_FILES = ('fast_common_v2.py', 'fastmerge_v2.py', 'prepare_parallel_v2.py', 'conservation_fast_v2.py',
              'fast_tools_cli.py')

# sha256 of ast.get_source_segment(<file text>, <top-level def>) in the S5_schema5 runner (fullsnap_production_v2 receipt
# runner_s5_schema5_20261126T061928Z.sha256; pipeline.py fee66378..., prepare_inputs.py cca427e3...,
# cleanup_checkpoints.py 7897b83a...). Computed by function_hashes() on 2026-11-26.
VALIDATED_SOURCES = {
    'pipeline.py:merge': '30f7ceabf246e5e3fc7b4a8ac05f32390670bc8902979f745c088b083510c7e8',
    'prepare_inputs.py:make_basis': 'fd0da0b0b7a9371f8d8ebd478efff9c703e3082028a9dbfb46e19211e92ed80c',
    'prepare_inputs.py:dataset': '6a724a03b3258e70f62e9ec1b09032b4429bda9b534f60a2321efd7253e8a81c',
    'prepare_inputs.py:coarsen_hist': '57ef0ee48d24af5ae1ed0bd57ded988862de00a6a2fad41f4b89518a2743f437',
    'prepare_inputs.py:histogram_median': 'becd562d76149221660213f00966937b1756b2a5966df3f9a4079f59f7a36319',
    'cleanup_checkpoints.py:clean': '451ac565269f93409e9d6c80985007a81198ded9a337fc51a966c6adee384efc',
    'cleanup_checkpoints.py:totals': 'abf8376a9906c90542164fd17c6a9a578b5a4ace660d27dfda0dd2d822c6b1e3',
}


def one_thread_env():
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(2**22), b''):
            h.update(block)
    return h.hexdigest()


def function_source(path, name):
    text = Path(path).read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(text, node)
    raise KeyError(f'{name} not found in {path}')


def function_hashes(runner):
    out = {}
    for key in VALIDATED_SOURCES:
        fname, func = key.split(':')
        out[key] = hashlib.sha256(function_source(Path(runner)/fname, func).encode()).hexdigest()
    return out


def check_runner(runner):
    """Refuse a runner whose reproduced functions differ from the validated texts. Returns provenance."""
    runner = Path(runner).resolve()
    got = function_hashes(runner)
    bad = sorted(k for k in VALIDATED_SOURCES if got[k] != VALIDATED_SOURCES[k])
    if bad:
        raise RuntimeError('Runner functions reproduced by the fast tools changed since their validation (BB F1): '
                           + ', '.join(bad) + '; re-validate the fast tools (bitwise gate) before using them')
    files = {n: sha256_file(runner/n) for n in ('pipeline.py', 'prepare_inputs.py', 'cleanup_checkpoints.py',
                                                'postrules.py', 'physics.py', 'truncation.py', 'xray_io.py', 'config.json',
                                                'radius_references.json') if (runner/n).exists()}
    return dict(runner=str(runner), function_sha256=got, file_sha256=files)


def tool_hashes():
    return {n: sha256_file(HERE/n) for n in TOOL_FILES if (HERE/n).exists()}


def utc_now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=_default)+'\n')
    tmp.replace(path)


def _default(x):
    import numpy as np
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def rusage():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(main_cpu_s=s.ru_utime+s.ru_stime, children_cpu_s=c.ru_utime+c.ru_stime,
                main_maxrss_GiB=s.ru_maxrss/2**20, children_largest_maxrss_GiB=c.ru_maxrss/2**20)


def worker_rusage():
    s = resource.getrusage(resource.RUSAGE_SELF)
    return dict(pid=os.getpid(), cpu_s=s.ru_utime+s.ru_stime, maxrss_GiB=s.ru_maxrss/2**20)


class TreeRSS:
    """Peak resident memory of this process and all its descendants (psutil, sampled every `dt` s)."""

    def __init__(self, dt=0.5):
        self.dt, self.peak, self._stop = dt, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        import psutil
        me = psutil.Process()
        while not self._stop.is_set():
            try:
                procs = [me]+me.children(recursive=True)
                rss = 0
                for p in procs:
                    try:
                        rss += p.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak = max(self.peak, rss)
            except Exception:
                pass
            self._stop.wait(self.dt)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        return False

    @property
    def peak_GiB(self):
        return self.peak/2**30


def _init(paths, skip_guard):
    """Worker initialiser (spawn context): one numerical thread, the tool and runner directories on sys.path."""
    one_thread_env()
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pipeline
    if skip_guard:            # synthetic laptop tests only; not reachable from the CLI
        pipeline.guard = lambda: None


def pool(procs, skip_guard=False):
    import multiprocessing as mp
    import pipeline
    paths = [str(HERE), str(Path(pipeline.__file__).resolve().parent)]
    return mp.get_context('spawn').Pool(procs, initializer=_init, initargs=(paths, skip_guard))


def sha_task(path):
    t = time.process_time()
    return str(path), sha256_file(path), time.process_time()-t
