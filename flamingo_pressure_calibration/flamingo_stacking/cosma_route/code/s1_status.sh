#!/bin/bash
# Stage-1 status (read-only; plan host, e.g. inside `ssh.exe strw-leukermeer bash -s`):  bash s1_status.sh <plan.json>
# VR1 (2026-12-02): disks from the plan (output_root, replica_root, runtime_root, /tmp); COSMA decoded + wire bytes.
# Supervisor lock holder, phase and chunk counts per output, running tasks, admission notes, failures, COSMA bytes so
# far, replicas on disk, disks, load/RAM, our processes, last supervisor events.
PLAN=${1:?usage: s1_status.sh plan.json}
PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python
nice -n 19 $PY -B - "$PLAN" <<'PYEOF'
import json, os, sys, glob, fcntl
from pathlib import Path
plan = json.loads(Path(sys.argv[1]).read_text())
rt, lock = Path(plan['runtime_root']), Path(plan['lock_dir'])
def held(p):
    if not p.exists(): return None
    fd = os.open(p, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(fd, fcntl.LOCK_UN); return None
    except BlockingIOError:
        return os.pread(fd, 300, 0).decode(errors='replace')
    finally:
        os.close(fd)
print('supervisor:', held(lock/'supervisor.lock') or 'NOT RUNNING')
try:
    st = json.loads((rt/'state'/'status.json').read_text())
except Exception as e:
    st = {}; print('no status.json', e)
m = st.get('machine', {})
print('status utc', st.get('utc'), '| exit', st.get('supervisor_exit'), '| blocked', st.get('blocked'))
print('machine: load %.1f, MemAvailable %.0f GiB, our RSS %.1f GiB (stage 0 %.1f, stage 1 %.1f), stage-0 procs %s lanes %s'
      % (m.get('load1', -1), m.get('mem_avail_gib', -1), m.get('rss_ours_gib', -1), m.get('rss_stage0_gib', -1),
         m.get('rss_stage1_gib', -1), m.get('n_stage0_procs'), m.get('n_stage0_lanes')))
for s, o in (st.get('outputs') or {}).items():
    print(f'  {s}: {o.get("phase")} {o.get("chunks", "")}', ('admission: ' + json.dumps(o.get('admission'))[:300]) if o.get('admission') else '')
print('running:', st.get('running'))
print('replicas on disk:', st.get('replicas_on_disk'), '| compute running:', st.get('n_compute_running'))
print('failed:', json.dumps(st.get('failed'))[:600])
led = rt/'receipts'/'cosma_ledger.jsonl'
if led.exists():
    rows = [json.loads(l) for l in led.read_text().splitlines() if l.strip()]
    tot = sum(r.get('bytes', 0) for r in rows if r.get('kind') != 'process_total')
    wire = sum(r.get('wire_bytes', 0) for r in rows if r.get('kind') == 'process_total')
    print('COSMA bytes so far: %.3f GB decoded/body, %.3f GB on the wire (process totals)' % (tot/1e9, wire/1e9))
import shutil
for k in ('output_root', 'replica_root', 'runtime_root'):
    p = Path(plan[k])
    while not p.exists(): p = p.parent
    print('disk %s %s: %.0f GiB free' % (k, plan[k], shutil.disk_usage(p).free/2**30))
n_del = len(glob.glob(str(rt/'receipts'/'deletion'/'*.json')))
print('deletion receipts:', n_del)
ev = rt/'logs'/'supervisor.jsonl'
if ev.exists():
    print('last events:'); [print('   ', l[:220]) for l in ev.read_text().splitlines()[-8:]]
PYEOF
echo "disks: $(df -h /tmp | awk 'NR>1{printf "%s %s free; ", $6, $4}')  load: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "our processes:"; ps -u nagainis -o pid,etime,pcpu,rss,args --sort=-pcpu | grep -v "ps -u\|sshd\|bash -s\|systemd\|sd-pam" | cut -c1-200 | head -15
