"""VR1 (2026-12-02): plan host instead of maas; disks = output_root, replica_root, runtime_root, /tmp; COSMA bytes = decoded
bytes of the task lines and wire bytes of the process_total lines of receipts/cosma_ledger.jsonl; staged inputs per output.

ST1 stage-1 status writer (plan host, production venv, read-only on the campaign): every --interval seconds it writes
RT/logs/st1_status.json (atomic) and appends one compact line to RT/logs/st1_status.jsonl.

    setsid nohup nice -n 19 $PY -B st1_status_writer.py --plan $RT/code/stage1_production.json [--interval 600] \
        > $RT/logs/st1_status_writer.out 2>&1 < /dev/null &

Content: supervisor (lock holder, pid file, alive), the supervisor's own state/status.json (phase and chunk counts per
output, running tasks, failures, admission notes), per output the receipts on disk (replica, extract, grid, verify passed,
deletion with gone/deleted, complete) and the tail lane driver (R/logs/drivers/lane_S_status.json: state, stage, path),
COSMA bytes (receipts/cosma_ledger.jsonl), replicas on disk, machine (load, MemAvailable, free disk on schelde, /tmp,
/data1), our processes (pid, elapsed, CPU, RSS, command), and the launch information (RT/logs/launch_info.json: roots,
PIDs, restart/stop commands, expected wall time). It holds its own flock (<lock_dir>/st1_status_writer.lock) and exits
after writing a final record once neither the supervisor nor any stage-1 task or tail lane driver is alive; then it also
writes RT/logs/supervisor_done.txt with s1_status.sh.
"""
import argparse
import fcntl
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402


def held(path):
    if not Path(path).exists():
        return None
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    except BlockingIOError:
        return os.pread(fd, 400, 0).decode(errors='replace') or 'held'
    finally:
        os.close(fd)


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, ValueError, TypeError):
        return False


def snapshot_status(plan, launch):
    import psutil
    rt, R = plan.root, Path(plan['output_root'])
    lock = Path(plan.lock_dir)
    st = S.read_json(rt/'state'/'status.json') or {}
    pidf = rt/'logs'/'supervisor.pid'
    sup_pid = pidf.read_text().strip() if pidf.exists() else None
    out = dict(utc=S.utc(), writer_pid=os.getpid(),
               supervisor=dict(lock_holder=held(lock/'supervisor.lock'), pid_file=sup_pid, pid_alive=alive(sup_pid),
                               status_utc=st.get('utc'), supervisor_exit=st.get('supervisor_exit'), blocked=st.get('blocked')),
               running_tasks=[n[:-5] for n in sorted(os.listdir(lock/'tasks')) if n.endswith('.lock') and held(lock/'tasks'/n)]
               if (lock/'tasks').is_dir() else [],
               failed=st.get('failed'), replicas_on_disk=st.get('replicas_on_disk'),
               n_compute_running=st.get('n_compute_running'), outputs={})
    for s in plan.outputs:
        root = R/f'{s:04d}'
        dele = [S.read_json(p) or {} for p in glob.glob(str(rt/'receipts'/'deletion'/f'{s:04d}_[0-9][0-9][0-9].json'))]
        ver = [S.read_json(p) or {} for p in glob.glob(str(rt/'receipts'/'verify'/f'{s:04d}_*.json'))]
        lane = S.read_json(R/'logs'/'drivers'/f'lane_{s}_status.json')
        o = dict(supervisor_phase=(st.get('outputs') or {}).get(str(s), {}).get('phase'),
                 supervisor_chunks=(st.get('outputs') or {}).get(str(s), {}).get('chunks'),
                 n_replica_receipts=len(glob.glob(str(rt/'receipts'/'replica'/f'{s:04d}_*.json'))),
                 n_extract_receipts=len(glob.glob(str(root/'files'/'file_*.json'))),
                 n_grid_receipts=len(glob.glob(str(root/'grid_files'/'gas_grid_*.json'))),
                 n_verify_passed=sum(1 for v in ver if v.get('passed')), n_verify_failed=sum(1 for v in ver if not v.get('passed')),
                 n_deleted=sum(1 for d in dele if d.get('state') == 'deleted'),
                 n_deleted_gone=sum(1 for d in dele if d.get('state') == 'deleted' and d.get('gone')),
                 complete=(rt/'receipts'/f'complete_{s:04d}.json').exists(),
                 particles=plan.policy(s)['particles'],
                 membership_staged=(S.read_json(plan.membership_receipt(s)) or {}).get('all_verified'),
                 soap_staged=(S.read_json(plan.soap_receipt(s)) or {}).get('verified'),
                 inputs_deleted=(S.read_json(plan.inputs_deletion_receipt(s)) or {}).get('state'),
                 catalogue=(root/'catalogue.json').exists())
        if lane:
            o['tail_lane'] = dict(state=lane.get('state'), current_stage=lane.get('current_stage'),
                                  driver_pid=lane.get('driver_pid'), driver_alive=alive(lane.get('driver_pid')),
                                  stop_reason=lane.get('stop_reason'), updated_utc=lane.get('updated_utc'),
                                  stages={k: dict(state=v.get('state'), path=v.get('path')) for k, v in (lane.get('stages') or {}).items()})
        out['outputs'][str(s)] = o
    led = rt/'receipts'/'cosma_ledger.jsonl'
    tot, wire = 0, 0
    if led.exists():
        for line in led.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get('kind') == 'process_total':
                wire += d.get('wire_bytes', 0)
            else:
                tot += d.get('bytes', 0)
    out['cosma_bytes'] = tot
    out['cosma_wire_bytes'] = wire
    load = os.getloadavg()
    out['machine'] = dict(load1=load[0], load5=load[1], mem_available_GiB=round(S.mem_available_gib(), 1),
                          output_free_GiB=round(S.free_gib(R), 1), replica_free_GiB=round(S.free_gib(plan['replica_root']), 1),
                          runtime_free_GiB=round(S.free_gib(rt), 1), tmp_free_GiB=round(S.free_gib('/tmp'), 2),
                          busy_procs=S.busy_procs())
    procs = []
    for p in psutil.process_iter(['pid', 'uids', 'cmdline', 'create_time', 'cpu_percent', 'memory_info']):
        try:
            if p.info['uids'].real != os.getuid():
                continue
            cmd = ' '.join(p.info['cmdline'] or [])
            if not cmd or 'sshd' in cmd or cmd.startswith(('-tcsh', 'tcsh', 'bash -s', '/usr/lib/systemd')):
                continue
            procs.append(dict(pid=p.info['pid'], elapsed_s=round(time.time() - p.info['create_time']),
                              rss_GiB=round((p.info['memory_info'].rss if p.info['memory_info'] else 0)/2**30, 2),
                              cmd=cmd[:180]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    out['our_processes'] = procs
    out['launch_info'] = launch
    return out


def stage1_alive(plan, snap):
    lock = Path(plan.lock_dir)
    if held(lock/'supervisor.lock'):
        return True
    if (lock/'tasks').is_dir() and any(held(lock/'tasks'/n) for n in os.listdir(lock/'tasks') if n.endswith('.lock')):
        return True
    for s in plan.outputs:
        lane = S.read_json(Path(plan['output_root'])/'logs'/'drivers'/f'lane_{s}_status.json') or {}
        if lane.get('config') == str(plan.runner_config) and alive(lane.get('driver_pid')) and lane.get('state') not in ('DONE', 'STOPPED'):
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--interval', type=float, default=600.)
    ap.add_argument('--once', action='store_true')
    a = ap.parse_args()
    plan = S.Plan(a.plan)
    S.set_low_priority()
    logs = plan.root/'logs'
    try:
        with S.exclusive(plan.lock_dir, 'st1_status_writer', what=f'{os.getpid()} {S.utc()}'):
            grace = 0
            while True:
                launch = S.read_json(logs/'launch_info.json')
                try:
                    rec = snapshot_status(plan, launch)
                except Exception as exc:  # noqa: BLE001  (a status failure never stops the writer)
                    rec = dict(utc=S.utc(), error=repr(exc)[:500])
                live = stage1_alive(plan, None)
                rec['stage1_alive'] = live
                try:
                    S.write_json(logs/'st1_status.json', rec)
                    small = dict(utc=rec.get('utc'), alive=live, sup=(rec.get('supervisor') or {}).get('pid_alive'),
                                 load=(rec.get('machine') or {}).get('load1'), mem=(rec.get('machine') or {}).get('mem_available_GiB'),
                                 out_free=(rec.get('machine') or {}).get('output_free_GiB'), busy=(rec.get('machine') or {}).get('busy_procs'),
                                 cosma_GB=round(rec.get('cosma_bytes', 0)/1e9, 2), wire_GB=round(rec.get('cosma_wire_bytes', 0)/1e9, 2),
                                 running=rec.get('running_tasks'), failed=rec.get('failed'),
                                 outputs={k: [v.get('supervisor_phase'), v.get('n_deleted'), (v.get('tail_lane') or {}).get('current_stage')]
                                          for k, v in (rec.get('outputs') or {}).items()})
                    with open(logs/'st1_status.jsonl', 'a') as f:
                        f.write(json.dumps(small, default=str) + '\n')
                except OSError:
                    pass
                if a.once:
                    return 0
                # two consecutive dead observations (one interval apart) before the final record: a supervisor restart
                # by hand between two ticks is not taken for the end
                grace = grace + 1 if not live else 0
                if grace >= 2:
                    rec['final'] = True
                    S.write_json(logs/'st1_status.json', rec)
                    r = subprocess.run(['bash', str(HERE/'s1_status.sh'), str(plan.path)], capture_output=True, text=True)
                    (logs/'supervisor_done.txt').write_text(r.stdout + r.stderr)
                    return 0
                time.sleep(a.interval)
    except S.LockHeld as exc:
        print(json.dumps(dict(refused=str(exc))))
        return S.EXIT_LOCKED


if __name__ == '__main__':
    sys.exit(main())
