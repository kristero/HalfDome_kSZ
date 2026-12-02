"""Run a single cluster command with priority, load and process-tree RAM guards.

Example: python guarded_run.py --log-root /scratch/me/logs -- python pipeline.py ...
One campaign process is one job; it processes snapshots sequentially. This
avoids generating hundreds of array jobs or exceeding the user's 20-job cap.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import psutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-root', type=Path, required=True)
    parser.add_argument('--rss-stop-gib', type=float, default=24.)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[0] == '--' else args.command
    if not command:
        parser.error('Supply a command after --')
    args.log_root.mkdir(parents=True, exist_ok=True)
    token = time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())
    env = os.environ.copy()
    env.update({k: '1' for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS']})
    env.update(PYTHONDONTWRITEBYTECODE='1', HDF5_USE_FILE_LOCKING='FALSE')

    def priority():
        os.nice(19)
        try:
            psutil.Process().ionice(psutil.IOPRIO_CLASS_BE, value=7)
        except OSError:
            pass

    total = psutil.virtual_memory().total
    floor = max(5*2**30, .12*total)
    if psutil.virtual_memory().available < floor or os.getloadavg()[0] >= .75*os.cpu_count():
        raise RuntimeError('Shared-node memory/load admission guard: retry later')
    started = time.time()
    peak = 0
    reason = None
    with (args.log_root/f'{token}.log').open('wb') as stream:
        child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 preexec_fn=priority, start_new_session=True)
        while child.poll() is None:
            try:
                processes = [psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                rss = sum(p.memory_info().rss for p in processes if p.is_running())
            except psutil.NoSuchProcess:
                rss = 0
            peak = max(peak, rss)
            available = psutil.virtual_memory().available
            if available < floor or rss > args.rss_stop_gib*2**30:
                reason = 'machine_memory_floor' if available < floor else 'process_tree_RSS'
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(1)
        code = child.wait()
    result = dict(command=command, host=os.uname()[1], returncode=code, guard_stop=reason,
                  seconds=time.time()-started, peak_RSS_GiB=peak/2**30, free_floor_GiB=floor/2**30)
    (args.log_root/f'{token}.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(code if code >= 0 else 1)


if __name__ == '__main__':
    main()
