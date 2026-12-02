"""Run one stage-1 task under its own flock (plan host local /tmp) and write its receipt; started detached by the supervisor.
VR1 (2026-12-02): the receipt also holds the CPU time (user, system) and the largest max RSS of the waited-for descendants
(getrusage RUSAGE_CHILDREN after the command: guarded_run and the runner process it waits for).

    python s1_task.py --plan P --name NAME [--guard-log-root DIR] -- command ...

The task lock <lock_dir>/tasks/NAME.lock is held for the task's whole life, so a restarted supervisor sees that the task
is still running (kernel-released flock: a dead task never leaves a stale lock). Receipt: <runtime>/state/tasks/NAME.json
(run_id, command, rc, times, and for guarded_run commands the guarded_run JSON it wrote, or admission_refused = true when
guarded_run refused to start). Exit code = the command's.
"""
import argparse
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--guard-log-root')
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command and a.command[0] == '--' else a.command
    plan = S.Plan(a.plan)
    S.set_low_priority()
    rec_path = plan.state/'tasks'/f'{a.name}.json'
    log_path = plan.logs/'tasks'/f'{a.name}.log'
    run_id = f'{a.name}:{S.stamp()}:{os.getpid()}'
    try:
        with S.exclusive(Path(plan.lock_dir)/'tasks', a.name, what=run_id, wait_s=10):
            before = set()
            if a.guard_log_root and Path(a.guard_log_root).is_dir():
                before = {p.name for p in Path(a.guard_log_root).glob('*.json')}
            t0, start = time.time(), S.utc()
            S.write_json(rec_path, dict(run_id=run_id, name=a.name, command=cmd, start_utc=start, state='running',
                                        pid=os.getpid()))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, 'ab') as log:
                log.write(f'\n===== {run_id} {start} {" ".join(cmd)}\n'.encode())
                log.flush()
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=S.child_env()).returncode
            ru = resource.getrusage(resource.RUSAGE_CHILDREN)
            rec = dict(run_id=run_id, name=a.name, command=cmd, start_utc=start, end_utc=S.utc(),
                       wall_s=time.time() - t0, rc=rc, state='finished',
                       children_cpu_user_s=ru.ru_utime, children_cpu_sys_s=ru.ru_stime,
                       children_max_rss_GiB=ru.ru_maxrss/2**20)
            if a.guard_log_root:
                new = sorted({p.name for p in Path(a.guard_log_root).glob('*.json')} - before)
                if new:
                    rec['guarded'] = S.read_json(Path(a.guard_log_root)/new[-1])
                    rec['guarded_json'] = str(Path(a.guard_log_root)/new[-1])
                else:
                    rec['admission_refused'] = rc != 0
            S.write_json(rec_path, rec)
            return rc
    except S.LockHeld as exc:
        print(json.dumps(dict(refused=str(exc))))
        return S.EXIT_LOCKED


if __name__ == '__main__':
    sys.exit(main())
