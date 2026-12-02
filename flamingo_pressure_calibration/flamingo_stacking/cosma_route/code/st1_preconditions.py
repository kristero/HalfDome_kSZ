"""VR1 pre-launch checks (plan host, production venv, read-only): host, runner identity, legacy modules, fast tools v2 (flag,
SHA256SUMS, check_runner + check_runner_sp on the deployed runner), FT2-or-later lane driver, fresh or resumable state,
disks, machine admission and the booking, our processes and /tmp dirs, COSMA listings and hypernova inputs.

    python st1_preconditions.py --plan <plan json> --out <json> [--resume]

VR1 generalisation (BB VR1_fgas8_leukermeer_route, 2026-12-02) of the FT2 copy (sha256 0cae2713...): every path and limit
comes from the plan (no maas / stage-0 constants); the stage-0 lane check is gone (no stage 0 on the plan host). Every check
writes its measured value and its limit; `all_passed` is the AND of the `ok` fields. Limits and sources:
  host        : socket host name = plan host.
  runner      : sha256 of every file in <runner_dir>/receipts/<runner_receipt>; file count = plan runner_files; receipt sha256 =
                plan runner_receipt_sha256 (written by VR1 on the laptop); legacy modules (<runner_dir>/../fullsnap_calibration)
                = laptop fullsnap_production_v2/receipts/legacy_imported_readonly_20261118.sha256 values.
  fast tools  : <fast_dir>/FAST_READY.json ready true and tools fast_merge/prepare_parallel ready; SHA256SUMS sha256 = flag value
                = plan tail_driver.sha256sums_expected (FT2 deploy2: 8caa8ffc...); every tool file = SHA256SUMS; the tools'
                own runner checks (fast_common_v2.check_runner, stackstats_fast_v2.check_runner_sp) accept the deployed runner.
  lane driver : <code>/lane_driver.py names fast_tools_cli_v2.py in FAST_CLI_NAMES (FT2-or-later duplicate-process guard)
                and takes --max-busy-procs (VR1).
  state       : no plan output folder under output_root and no runtime state/receipts/mirror (first launch; the route code
                lives in <runtime_root>/code); --resume skips this check.
  disk        : output_root free >= plan limits.output_min_free_gib; replica_root free >= replica_min_free_gib + max_replicas x
                replica GiB + max_tasks_alone x extraction scratch; runtime_root free >= 50 GiB (staged membership + SOAP).
  machine     : MemAvailable - ours_rss_cap >= guarded_run floor (max(5, 0.12 x MemTotal)); load1 + max_busy_procs < 0.75 x cpus.
  processes   : no campaign process of ours (any runner, lane driver, supervisor, task, fast tool); lock dir absent unless
                --resume; slot dir: no slot held.
  COSMA       : (wire bytes of the listing -> --ledger) for every plan output: listing of the output dir (membership_SSSS 64 files), swift_snapshot_SSSS (64 files)
                if policy particles = cosma; SOAP-HBT halo_properties_SSSS.hdf5 listed if policy soap = cosma.
  hypernova   : top + 64 chunks if particles = hypernova; halo_properties_SSSS.hdf5 if soap = hypernova.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402

GiB = 2**30
# laptop fullsnap_production_v2/receipts/legacy_imported_readonly_20261118.sha256
LEGACY = {'common.py': 'afb677d837231dde4ab2537e51b552c338afd5e3fda09751a9ac6f998fdcce30',
          'flamingo_io.py': '46d9c71615d8d6089228d4697685cdc9dcab4c773cf66684cd88db1577f2a0be',
          'catalogue_stage.py': '52996e99cc36cf16bf4d7780b05ac73d3f3ad4f9a4162911bfacc4c441dff1db'}
CAMPAIGN = ('pipeline.py', 'gas_grid.py', 'lane_driver.py', 's1_supervisor.py', 's1_task.py', 's1_cosma.py',
            'fast_tools_cli.py', 'fast_tools_cli_v2.py', 'cleanup_checkpoints.py', 'run_campaign.py', 'guarded_run.py')
FAST_CHECK = r'''
import json, sys
fd, runner = sys.argv[1], sys.argv[2]
sys.path[0:0] = [fd, runner]
import fast_common_v2 as FC
out = dict(check_runner=None, check_runner_sp=None)
try:
    out['check_runner'] = dict(ok=True, function_sha256=FC.check_runner(runner)['function_sha256'])
except Exception as e:
    out['check_runner'] = dict(ok=False, error=repr(e)[:400])
try:
    import postrules as R
    import stackstats_fast_v2 as SF
    out['check_runner_sp'] = dict(ok=True, function_sha256=SF.check_runner_sp(runner, R)['function_sha256'])
except Exception as e:
    out['check_runner_sp'] = dict(ok=False, error=repr(e)[:400])
print(json.dumps(out))
'''
COSMA_LIST = r'''
import json, ssl, sys
W = [0]
_ri = ssl.SSLSocket.recv_into
def _cnt(self, b, n=0, f=0):
    k = _ri(self, b, n, f); W[0] += k or 0; return k
ssl.SSLSocket.recv_into = _cnt
from hdfstream.connection import Connection
from hdfstream.config import get_config
srv = get_config().resolve_alias("cosma", None)[0]
c = Connection(srv)
out = {}
for p in sys.argv[1:]:
    try:
        r = c.request_path(p)
        out[p] = dict(files=sorted((r.get("files") or {}).keys()), dirs=sorted((r.get("directories") or {}).keys()))
    except Exception as e:
        out[p] = dict(error=repr(e)[:200])
print(json.dumps(dict(server=srv, listings=out, wire_bytes=W[0])))
'''


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def slot_held(folder):
    held = []
    for p in sorted(Path(folder).glob('slot*.lock')) if Path(folder).is_dir() else []:
        fd = os.open(p, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except BlockingIOError:
            held.append(p.name)
        finally:
            os.close(fd)
    return held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resume', action='store_true', help='restart after a stop: existing state/outputs are expected')
    ap.add_argument('--ledger', help='COSMA byte ledger (jsonl) for the listing; default <runtime_root>/deploy_receipts/cosma_ledger_preconditions.jsonl')
    a = ap.parse_args()
    plan = S.Plan(a.plan)
    a.ledger = a.ledger or str(plan.root/'deploy_receipts'/'cosma_ledger_preconditions.jsonl')
    P, L = plan.d, plan['limits']
    res = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host=socket.gethostname(), plan=str(plan.path),
               plan_sha256=sha(plan.path), resume=a.resume, checks={})
    C = res['checks']
    C['host'] = dict(host=socket.gethostname(), plan_host=P['host'], ok=S.on_host())

    # ---- runner identity
    runner = plan.runner
    rec = runner/'receipts'/P['runner_receipt']
    bad, n = [], 0
    for line in rec.read_text().splitlines():
        if not line.strip():
            continue
        d, name = line.split(None, 1)
        n += 1
        if sha(runner/name.strip()) != d:
            bad.append(name.strip())
    on_disk = sorted(p.name for p in runner.iterdir() if p.is_file())
    listed = sorted(line.split(None, 1)[1].strip() for line in rec.read_text().splitlines() if line.strip())
    legacy = {name: sha(runner.parent/'fullsnap_calibration'/name) == d for name, d in LEGACY.items()}
    C['runner'] = dict(receipt=str(rec), receipt_sha256=sha(rec), expected_receipt_sha256=P['runner_receipt_sha256'],
                       files=n, expected_files=P['runner_files'], files_differing=bad,
                       files_not_in_receipt=sorted(set(on_disk) - set(listed)), legacy_equal=legacy,
                       runner_config_is_plan_launch_config=str(Path(P['launch_config']).resolve()) == str((runner/'config.json').resolve()))
    C['runner']['ok'] = (not bad and n == P['runner_files'] and all(legacy.values()) and len(legacy) == 3
                         and C['runner']['receipt_sha256'] == P['runner_receipt_sha256']
                         and not C['runner']['files_not_in_receipt'] and C['runner']['runner_config_is_plan_launch_config'])

    # ---- fast tools v2
    td = P['tail_driver']
    fd = Path(td['fast_dir'])
    flag_text = (fd/'FAST_READY.json').read_text()
    flag = json.loads(flag_text)
    tdir = Path(flag.get('tools_dir') or fd)
    tbad = []
    for line in (tdir/'SHA256SUMS').read_text().splitlines():
        if line.strip():
            d, name = line.split(None, 1)
            name = name.strip().lstrip('*')
            if not (tdir/name).exists() or sha(tdir/name) != d:
                tbad.append(name)
    pr = subprocess.run([S.PROD_PY, '-I', '-B', '-c', FAST_CHECK, str(tdir), str(runner)], capture_output=True, text=True,
                        timeout=600, env=S.child_env())
    try:
        rc = json.loads(pr.stdout.strip().splitlines()[-1])
    except Exception as exc:  # noqa: BLE001
        rc = dict(parse_error=repr(exc), stderr=pr.stderr[-600:])
    C['fast_tools'] = dict(flag=str(fd/'FAST_READY.json'), flag_sha256=hashlib.sha256(flag_text.encode()).hexdigest(),
                           ready=flag.get('ready'), tools_ready={k: v.get('ready') for k, v in (flag.get('tools') or {}).items()},
                           tools_dir=str(tdir), sha256sums_sha256=sha(tdir/'SHA256SUMS'), flag_expected=flag.get('sha256sums_sha256'),
                           plan_expected=td.get('sha256sums_expected'), files_differing=tbad, scope=flag.get('scope'),
                           runner_checks=rc)
    C['fast_tools']['ok'] = (flag.get('ready') is True and not tbad
                             and C['fast_tools']['sha256sums_sha256'] == flag.get('sha256sums_sha256') == td.get('sha256sums_expected')
                             and all(C['fast_tools']['tools_ready'].get(t) for t in ('fast_merge', 'prepare_parallel'))
                             and (rc.get('check_runner') or {}).get('ok') is True and (rc.get('check_runner_sp') or {}).get('ok') is True)

    # ---- lane driver copy (FT2-or-later guard + VR1 args)
    ld = (HERE/'lane_driver.py').read_text()
    C['lane_driver'] = dict(path=str(HERE/'lane_driver.py'), sha256=sha(HERE/'lane_driver.py'),
                            guards_cli_v2="'fast_tools_cli_v2.py'" in ld.split('FAST_CLI_NAMES', 1)[1].split('\n', 1)[0],
                            vr1_args=all(k in ld for k in ('--max-busy-procs', '--floor-gib', '--load-max', '--budget-gib')))
    C['lane_driver']['ok'] = C['lane_driver']['guards_cli_v2'] and C['lane_driver']['vr1_args']

    # ---- fresh state (first launch)
    R = Path(P['output_root'])
    present = [f'{s:04d}' for s in plan.outputs if (R/f'{s:04d}').exists()]
    old_state = [str(d) for d in (plan.state, plan.receipts, plan.mirror) if d.exists()]
    C['state'] = dict(outputs_present=present, runtime_state_present=old_state, resume=a.resume)
    C['state']['ok'] = a.resume or (not present and not old_state)

    # ---- disks
    rep_gib = 7.6e9/GiB                              # one gas-only replica (ST1: 7.59 GB per chunk)
    scratch = 4.25*1.1 + 5                           # extraction scratch per task (runner scratch_batch_GiB 4.25)
    need_rep = L['replica_min_free_gib'] + L['max_replicas']*rep_gib + L['max_tasks_alone']*scratch
    disk = dict(output_root=str(R), output_free_GiB=round(S.free_gib(R), 1), output_min_free_GiB=L['output_min_free_gib'],
                replica_root=P['replica_root'], replica_free_GiB=round(S.free_gib(P['replica_root']), 1),
                replica_need_GiB=round(need_rep, 1), scratch_root=P['scratch_root'],
                scratch_same_fs_as_replicas=os.stat(S.free_path(P['scratch_root'])).st_dev == os.stat(S.free_path(P['replica_root'])).st_dev,
                runtime_root=str(plan.root), runtime_free_GiB=round(S.free_gib(plan.root), 1), runtime_min_free_GiB=50.0,
                tmp_free_GiB=round(S.free_gib('/tmp'), 2))
    disk['ok'] = (disk['output_free_GiB'] >= L['output_min_free_gib'] and disk['replica_free_GiB'] >= need_rep
                  and disk['runtime_free_GiB'] >= 50.0 and disk['tmp_free_GiB'] >= 1.0)
    C['disk'] = disk

    # ---- machine admission + booking
    mem, floor = S.mem_available_gib(), S.machine_floor_gib()
    load = os.getloadavg()
    C['machine'] = dict(mem_available_GiB=round(mem, 1), mem_total_GiB=round(S.mem_total_gib(), 1), floor_GiB=round(floor, 1),
                        ours_rss_cap_GiB=L['ours_rss_cap_gib'], load1=load[0], load5=load[1], load_max=S.machine_load_max(),
                        max_busy_procs=L['max_busy_procs'], cpus=os.cpu_count(),
                        other_users_top=subprocess.run(['bash', '-c', "ps -eo user,pcpu,rss --no-headers | awk '$1!=\"'\"$USER\"'\"{c[$1]+=$2; r[$1]+=$3} END{for(u in c) if(c[u]>50) printf \"%s cpu%%=%.0f rssGiB=%.1f\\n\", u, c[u], r[u]/1048576}'"],
                                                       capture_output=True, text=True).stdout.strip().splitlines())
    C['machine']['ok'] = mem - L['ours_rss_cap_gib'] >= floor and load[0] + L['max_busy_procs'] < S.machine_load_max()

    # ---- our processes, lock dir, slots
    ps = subprocess.run(['ps', '-u', os.environ.get('USER', 'nagainis'), '-o', 'pid=,args='], capture_output=True, text=True).stdout
    busy = [ln.strip()[:200] for ln in ps.splitlines() if any(k in ln for k in CAMPAIGN) and 'st1_preconditions' not in ln]
    C['processes'] = dict(campaign_processes=busy, lock_dir_exists=Path(plan.lock_dir).exists(),
                          slots_held=slot_held(plan.slot_dir), scratch_exists=Path(P['scratch_root']).exists())
    C['processes']['ok'] = not busy and not C['processes']['slots_held'] and (a.resume or not C['processes']['lock_dir_exists'])

    # ---- COSMA listings (probe venv, no data)
    paths, want = [], {}
    for s in plan.outputs:
        pol = plan.policy(s)
        base = plan.cosma_snapdir(s)
        paths.append(base)
        paths.append(plan.cosma_memberdir(s))
        want[plan.cosma_memberdir(s)] = 64
        if pol['particles'] == 'cosma':
            paths.append(f'{base}/swift_snapshot_{s:04d}')
            want[f'{base}/swift_snapshot_{s:04d}'] = 64
    paths.append(plan.cosma_soapdir())
    t0 = time.time()
    pr = subprocess.run([S.PROBE_PY, '-I', '-c', COSMA_LIST] + paths, capture_output=True, text=True, timeout=600)
    cos = dict(rc=pr.returncode, seconds=round(time.time() - t0, 1), stderr=pr.stderr[-600:])
    try:
        got = json.loads(pr.stdout.strip().splitlines()[-1])
        lst, cos['wire_bytes'] = got['listings'], got.get('wire_bytes')
    except Exception as exc:  # noqa: BLE001
        lst, cos['parse_error'] = {}, repr(exc)
    S.log_line(a.ledger, kind='preconditions_listing', plan=str(plan.path), paths=len(paths), wire_bytes=cos.get('wire_bytes'),
               seconds=cos['seconds'], rc=pr.returncode)
    cos['file_counts'] = {p: len((lst.get(p) or {}).get('files') or []) for p in want}
    soap_files = set((lst.get(plan.cosma_soapdir()) or {}).get('files') or [])
    cos['soap_missing'] = [s for s in plan.outputs if plan.policy(s)['soap'] == 'cosma' and f'halo_properties_{s:04d}.hdf5' not in soap_files]
    cos['top_missing'] = [s for s in plan.outputs if f'flamingo_{s:04d}.hdf5' not in set((lst.get(plan.cosma_snapdir(s)) or {}).get('files') or [])]
    cos['ok'] = (pr.returncode == 0 and all(cos['file_counts'][p] == k for p, k in want.items()) and not cos['soap_missing']
                 and not cos['top_missing'])
    C['cosma'] = cos

    # ---- hypernova inputs (read-only stat)
    miss = []
    for s in plan.outputs:
        pol = plan.policy(s)
        if pol['particles'] == 'hypernova':
            for p in [plan.hyper_top(s)] + [plan.hyper_chunk(s, f) for f in range(64)]:
                if not p.is_file():
                    miss.append(str(p))
        if pol['soap'] == 'hypernova' and not plan.hyper_soap(s).is_file():
            miss.append(str(plan.hyper_soap(s)))
    C['hypernova'] = dict(missing=miss, ok=not miss)

    res['all_passed'] = all(v.get('ok') for v in C.values())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(all_passed=res['all_passed'], ok={k: v.get('ok') for k, v in C.items()})))


if __name__ == '__main__':
    main()
