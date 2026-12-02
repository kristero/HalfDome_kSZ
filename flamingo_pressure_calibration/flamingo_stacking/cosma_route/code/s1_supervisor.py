"""Stage-1 supervisor (production venv, plan host): COSMA chunk stream -> v2 extract + gas grid -> verify -> delete, per output,
then the runner's own tail (run_campaign --run: merge, grid merge, prepare, conservation check).

VR1 (BB VR1_fgas8_leukermeer_route, 2026-12-02) generalisation of the ST1 copy:
  * host: the plan host instead of maas (locks/slots on its /tmp);
  * per-output source policy (plan `policy`): COSMA tasks `SSSS_membership` (64 whole membership files) and `SSSS_soap`
    (whole SOAP file, policy soap = cosma) run after `SSSS_cosmasetup` and before the mirror setup, for at most
    limits.max_staged_outputs outputs that are not complete (plan order); hypernova-particle outputs have no build/delete:
    a chunk is todo -> extracted + gridded -> verified = done;
  * admission derived from the machine with guarded_run's rule (floor max(5 GiB, 0.12 x MemTotal), load < 0.75 x cpus) plus
    the booking budgets of the plan (limits.max_busy_procs busy processes of ours, limits.ours_rss_cap_gib); stage-0
    detection only if stage0_marker is set; extraction scratch and replicas on node-local disk (replica_min_free_gib);
  * tails: the FT2 lane driver copy with the same machine-derived admission and the booking budgets (st1_tail.sh args);
  * after receipts/complete_SSSS.json: `SSSS_inputsdel` deletes the staged COSMA inputs listed in delete_after_tail.
ST1 copy (2026-11-29): with plan key `tail_driver` the tail is the stage-0 lane driver (st1_tail.sh -> lane_driver.py), which
runs the same stage commands with the F1 fast merge / parallel prepare (FAST_READY.json); without it, unchanged.

    python s1_supervisor.py --plan P [--snaps 75 27 17] [--files 17 ...] [--no-tail] [--stop-after KIND] [--tick 30]

Restartable: every state is read back from receipts on disk at each tick (nothing is kept only in memory):
  output: cosma setup (state/SSSS/cosma_setup.json) -> runner config (receipts/config.json) -> mirror setup
          (receipts/setup/SSSS.json) -> preflight (<output_root>/SSSS/preflight.json admitted) -> catalogue
          (catalogue.json) -> 64 chunks -> tail (state/tasks/SSSS_tail.json rc 0 + products) -> receipts/complete_SSSS.json
  chunk:  todo -> built (receipts/replica/SSSS_FFF.json + replica on disk) -> extracted (files/file_FFF.json) and gridded
          (grid_files/gas_grid_FFF.json; both may run at once) -> verified (receipts/verify, passed) -> deleted
          (receipts/deletion/SSSS_FFF.json state deleted)
Every task runs detached through s1_task.py, which holds the task's flock on maas-local /tmp: a task that outlives a
supervisor is seen as running by the next one. The supervisor itself holds <lock_dir>/supervisor.lock.

Admission (plan 'limits'; STAGE1_PLAN.md section 4), checked before every new compute task (extract, grid, catalogue,
tail): 1-min load < load_max; MemAvailable - H0 - task_rss_stop >= mem_floor with H0 = max(0, stage0_peak - RSS of the
stage-0 trees) while stage 0 runs (else 0); RSS of all our processes + task_rss_stop <= ours_rss_cap; running stage-1
extract/grid/catalogue tasks < max_tasks_stage0_running (stage 0 running) or max_tasks_alone, tails < max_tails;
extraction scratch on maas /tmp; at most one new compute task per tick. Builds: at most max_builds at once, replicas on disk (incl. in flight) <= max_replicas,
schelde free - replica >= schelde_min_free. COSMA failures (exit 2): two in a row pause builds 10 min doubling to 60 min,
the streak's attempts are refunded (<= 3 refunds per file), attempts_cosma per file. Local failures (exit 3): 5 min wait,
attempts_local per file, 3 in a row -> BLOCKED_LOCAL_IO. Failed verification keeps the replica (NEEDS_ATTENTION).
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s1_common as S  # noqa: E402

KINDS = ['build', 'extract', 'grid', 'verify', 'delete']
COMPUTE = {'extract', 'grid', 'catalogue'}     # tails: own cap max_tails (same load/memory admission)
COSMA_TASKS = ('_build', '_cosmasetup', '_membership', '_soap')     # VR1: every task that holds COSMA stream slots
STOP = False


def _term(*_):
    global STOP
    STOP = True


class Sup:
    def __init__(self, plan, args):
        self.p, self.a = plan, args
        self.L = plan['limits']
        self.cfg = None
        self.snaps = args.snaps or plan.outputs
        self.att_path = plan.state/'attempts.json'
        self.att = S.read_json(self.att_path, None) or dict(consumed=[], counts={}, wait_until={}, cosma_streak=0,
                                                              local_streak=0, pause_until=0, n_pauses=0, refunds={},
                                                              failed={}, events=[])
        self.launched_this_tick = False
        self.n_files = {}

    # ------------------------------------------------------------ helpers
    def save(self):
        self.att['events'] = self.att['events'][-200:]
        self.att['consumed'] = self.att['consumed'][-5000:]
        try:
            S.write_json(self.att_path, self.att)
        except OSError as exc:
            S.log_line(self.p.logs/'supervisor.jsonl', error='attempts write', detail=repr(exc))

    def event(self, **kw):
        kw['utc'] = S.utc()
        self.att['events'].append(kw)
        S.log_line(self.p.logs/'supervisor.jsonl', **kw)

    def output_root(self, s):
        return Path(self.p['output_root'])/f'{s:04d}'

    def task_name(self, s, f, kind):
        return f'{s:04d}_{kind}' if f is None else f'{s:04d}_{f:03d}_{kind}'

    def running(self, name):
        path = Path(self.p.lock_dir)/'tasks'/f'{name}.lock'
        if not path.exists():
            return False
        import fcntl
        fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    def receipt(self, name):
        return S.read_json(self.p.state/'tasks'/f'{name}.json')

    def launch(self, name, cmd, guard_root=None):
        argv = [sys.executable, '-B', str(HERE/'s1_task.py'), '--plan', str(self.p.path), '--name', name]
        if guard_root:
            argv += ['--guard-log-root', str(guard_root)]
        argv += ['--'] + [str(c) for c in cmd]
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, env=S.child_env())
        self.event(launch=name)
        self.launched_any = True
        if getattr(self, 'm', None) is not None:   # VR1c (a): count this launch for the rest of the tick
            self.m['busy_procs'] += 1
        time.sleep(2)

    def guarded(self, name, runner_cmd, rss=None):
        root = self.p.logs/'runner'/name
        root.mkdir(parents=True, exist_ok=True)
        cmd = [S.PROD_PY, '-B', str(self.p.runner/'guarded_run.py'), '--log-root', str(root), '--rss-stop-gib',
               str(rss or self.L['task_rss_stop_gib']), '--'] + runner_cmd
        return cmd, root

    def pl(self, *args):
        return [S.PROD_PY, '-B', str(self.p.runner/'pipeline.py'), '--config', str(self.p.runner_config)] + list(args)

    # ------------------------------------------------------------ machine and admission
    def machine(self):
        import psutil
        procs = S.our_processes()
        marks = (str(self.p.runner_config), str(HERE), str(self.p.path))
        s1, s0, rss_all, lanes, busy = [], [], 0, 0, 0
        marker = self.p.get('stage0_marker')          # VR1: optional (no stage 0 on the plan host)
        for pr in procs:
            try:
                cmd = ' '.join(pr.info['cmdline'] or [])
                r = pr.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            rss_all += r
            busy += not any(m in cmd for m in S.IDLE_MARKERS)      # VR1: booking cap counts busy processes
            if any(m in cmd for m in marks):
                s1.append(r)
            elif marker and marker in cmd:          # the stage-0 campaign trees (its output_root/code)
                s0.append(r)
                lanes += 'run_campaign.py' in cmd
        tmp_free = S.free_gib(self.p['scratch_root'])
        return dict(load1=S.load1(), mem_avail_gib=S.mem_available_gib(), rss_ours_gib=rss_all/2**30,
                    rss_stage1_gib=sum(s1)/2**30, rss_stage0_gib=sum(s0)/2**30, n_stage0_procs=len(s0),
                    n_stage0_lanes=lanes, stage0_running=len(s0) > 0, scratch_free_gib=tmp_free,
                    busy_procs=busy, mem_floor_gib=S.machine_floor_gib(), load_max=self.load_max(),
                    replica_free_gib=S.free_gib(self.p['replica_root']),
                    output_free_gib=S.free_gib(self.p['output_root']), runtime_free_gib=S.free_gib(self.p.root))

    def load_max(self):
        """VR1: guarded_run's start refusal (0.75 x cpus), or the plan value if it is lower."""
        v = self.L.get('load_max')
        return S.machine_load_max() if v in (None, 'machine') else min(float(v), S.machine_load_max())

    def admit_compute(self, m, n_compute, kind, n_extract=0):
        L = self.L
        why = []
        cap = L['max_tasks_stage0_running'] if m['stage0_running'] else L['max_tasks_alone']
        if kind != 'tail' and n_compute >= cap:
            why.append(f'compute tasks {n_compute} >= {cap}')
        if m['load1'] >= m['load_max']:
            why.append(f'load {m["load1"]:.1f} >= {m["load_max"]:.1f}')
        h0 = max(0.0, L.get('stage0_peak_gib', 0) - m['rss_stage0_gib']) if m['stage0_running'] else 0.0
        if m['mem_avail_gib'] - h0 - L['task_rss_stop_gib'] < m['mem_floor_gib']:
            why.append(f'memory {m["mem_avail_gib"]:.0f} - H0 {h0:.0f} - {L["task_rss_stop_gib"]} < {m["mem_floor_gib"]:.1f}')
        if m['rss_ours_gib'] + L['task_rss_stop_gib'] > L['ours_rss_cap_gib']:
            why.append(f'our RSS {m["rss_ours_gib"]:.0f} + {L["task_rss_stop_gib"]} > {L["ours_rss_cap_gib"]}')
        if m['busy_procs'] + 1 > L['max_busy_procs']:          # VR1: booking (busy processes of ours)
            why.append(f'busy processes {m["busy_procs"]} + 1 > {L["max_busy_procs"]}')
        if kind == 'extract':
            need = (n_extract + 1)*(self.cfg['scratch_batch_GiB']*1.1 + 5)
            if m['scratch_free_gib'] < need:
                why.append(f'scratch free {m["scratch_free_gib"]:.1f} < {need:.1f} GiB')
        if self.launched_this_tick:
            why.append('one launch per tick')
        return not why, why

    # ------------------------------------------------------------ chunk state
    def chunk_state(self, s, f):
        p = self.p
        if (S.read_json(p.deletion_receipt(s, f)) or {}).get('state') == 'deleted':
            return 'deleted'
        v = S.read_json(p.verify_receipt(s, f))
        if v is not None:
            if not p.cosma_particles(s):        # VR1: hypernova chunk (symlink): verified is the end state
                return 'done' if v.get('passed') else 'verify_failed'
            return 'verified' if v.get('passed') else 'verify_failed'
        root = self.output_root(s)
        ext = (root/'files'/f'file_{f:03d}.json').exists()
        grd = (root/'grid_files'/f'gas_grid_{f:03d}.json').exists()
        if not p.cosma_particles(s):            # VR1: the source is always present
            return 'processed' if ext and grd else 'built' + ('+extracted' if ext else '') + ('+gridded' if grd else '')
        rep = S.read_json(p.replica_receipt(s, f))
        built = rep is not None and p.chunk(s, f).exists() and p.chunk(s, f).stat().st_size == rep.get('file_bytes')
        if ext and grd:
            return 'processed' if built else 'INCONSISTENT'
        if built:
            return 'built' + ('+extracted' if ext else '') + ('+gridded' if grd else '')
        if ext or grd:
            return 'INCONSISTENT'
        return 'todo'

    # ------------------------------------------------------------ finished-task bookkeeping
    def consume(self, name, kind, s, f):
        r = self.receipt(name)
        if not r or r.get('state') != 'finished' or r['run_id'] in self.att['consumed']:
            return
        self.att['consumed'].append(r['run_id'])
        key = name
        rc = r['rc']
        cnt = self.att['counts'].setdefault(key, {})
        if rc == 0:
            if kind in ('build', 'membership', 'soap'):
                self.att['cosma_streak'] = 0
                self.att['local_streak'] = 0
                self.att['streak_files'] = []
            self.event(done=name, rc=0, wall_s=round(r.get('wall_s', 0)))
            return
        if r.get('admission_refused'):
            self.att['wait_until'][key] = time.time() + 300
            self.event(done=name, rc=rc, note='guarded_run admission refused; retry in 5 min (no attempt used)')
            return
        if kind in ('build', 'membership', 'soap'):          # VR1: staging downloads are COSMA tasks too
            if rc == S.EXIT_COSMA:
                cnt['cosma'] = cnt.get('cosma', 0) + 1
                self.att['cosma_streak'] += 1
                self.att['local_streak'] = 0
                streak = self.att.setdefault('streak_files', [])
                streak.append(key)
                if self.att['cosma_streak'] >= 2:
                    pause = min(3600, 600*2**self.att['n_pauses'])
                    self.att['pause_until'] = time.time() + pause
                    self.att['n_pauses'] += 1
                    for k in set(streak):          # refund the streak's attempts (<= 3 per file)
                        if self.att['refunds'].get(k, 0) < 3:
                            self.att['refunds'][k] = self.att['refunds'].get(k, 0) + 1
                            self.att['counts'][k]['cosma'] = max(0, self.att['counts'][k].get('cosma', 0) - 1)
                    self.att['streak_files'] = []
                    self.event(pause_s=pause, reason='two COSMA failures in a row (outage pause)')
                if cnt['cosma'] >= self.L['attempts_cosma']:
                    self.att['failed'][key] = 'COSMA failures'
            elif rc == S.EXIT_LOCAL:
                cnt['local'] = cnt.get('local', 0) + 1
                self.att['local_streak'] += 1
                self.att['wait_until'][key] = time.time() + 300
                if cnt['local'] >= self.L['attempts_local']:
                    self.att['failed'][key] = 'local failures'
            else:
                self.att['failed'][key] = f'{kind} exit {rc}'
            if kind == 'build':
                self.delete_partial(s, f)
        else:
            g = r.get('guarded') or {}
            if g.get('guard_stop') == 'machine_memory_floor':
                cnt['mem'] = cnt.get('mem', 0) + 1
                self.att['wait_until'][key] = time.time() + 600
                if cnt['mem'] >= 3:
                    self.att['failed'][key] = 'stopped 3 times at the machine memory floor'
            else:
                self.att['failed'][key] = f'{kind} exit {rc}' + (f' guard_stop {g.get("guard_stop")}' if g else '')
        self.event(done=name, rc=rc, failed=self.att['failed'].get(key))

    def delete_partial(self, s, f):
        part = Path(str(self.p.chunk(s, f)) + '.partial')
        if part.is_file() and not part.is_symlink():
            rec = dict(utc=S.utc(), kind='partial_replica', path=str(part), bytes=part.stat().st_size,
                       reason='unfinished build (failed); raw gas not kept')
            S.write_json(self.p.receipts/'deletion'/f'{part.name}.{S.stamp()}.json', rec)
            part.unlink()
            self.event(deleted_partial=str(part), bytes=rec['bytes'])

    # ------------------------------------------------------------ VR1: staged COSMA inputs (membership, SOAP)
    def staged(self, s):
        p, pol = self.p, self.p.policy(s)
        ok = True
        if pol['membership'] == 'cosma':
            ok &= bool((S.read_json(p.membership_receipt(s)) or {}).get('all_verified'))
        if pol['soap'] == 'cosma':
            ok &= bool((S.read_json(p.soap_receipt(s)) or {}).get('verified'))
        return ok

    def inputs_deleted(self, s):
        r = S.read_json(self.p.inputs_deletion_receipt(s)) or {}
        return r.get('state') == 'deleted' and r.get('all_gone')

    def inputs_to_delete(self, s):
        pol, which = self.p.policy(s), set(self.p.get('delete_after_tail') or [])
        has = ('membership' in which and pol['membership'] == 'cosma') or ('soap' in which and pol['soap'] == 'cosma')
        return has and not self.inputs_deleted(s)

    def n_staged_open(self, exclude):
        """Outputs (other than `exclude`) whose staged COSMA inputs are on disk or being staged."""
        n = 0
        for s in self.snaps:
            if s == exclude:
                continue
            pol = self.p.policy(s)
            if pol['membership'] != 'cosma' and pol['soap'] != 'cosma':
                continue
            staging = any(self.running(self.task_name(s, None, k)) for k in ('membership', 'soap'))
            present = (self.p.membership_receipt(s).exists() or self.p.soap_receipt(s).exists()) and not self.inputs_deleted(s)
            n += bool(staging or present)
        return n

    def delete_staging_partials(self, s):
        """Unfinished membership/SOAP downloads of output s whose staging task is not running: deleted with receipts."""
        for kind, folder in (('membership', self.p.membdir(s)), ('soap', self.p.soap(s).parent)):
            if self.running(self.task_name(s, None, kind)) or not folder.is_dir() or folder.is_symlink():
                continue
            pat = f'membership_{s:04d}.*.hdf5.partial' if kind == 'membership' else f'halo_properties_{s:04d}.hdf5.partial'
            for part in folder.glob(pat):
                if part.is_file() and not part.is_symlink():
                    rec = dict(utc=S.utc(), kind=f'partial_{kind}', path=str(part), bytes=part.stat().st_size,
                               reason='unfinished COSMA download (failed or stopped); restarted from byte 0 next time')
                    S.write_json(self.p.receipts/'deletion'/f'{part.name}.{S.stamp()}.json', rec)
                    part.unlink()
                    self.event(deleted_partial=str(part), bytes=rec['bytes'])

    def gate_of(self, name):
        """'failed' (never relaunched without --retry-failed), 'wait' (retry time not reached) or 'ok'."""
        if name in self.att['failed']:
            return 'failed'
        if self.att['wait_until'].get(name, 0) > time.time():
            return 'wait'
        return 'ok'

    # ------------------------------------------------------------ one tick
    def tick(self):
        p, L = self.p, self.L
        self.launched_this_tick = False
        self.launched_any = False
        stop_rank = KINDS.index(self.a.stop_after) if self.a.stop_after in KINDS else len(KINDS)
        m = self.machine()
        self.m = m          # VR1c (a): launch() keeps busy_procs current within this tick
        status = dict(utc=S.utc(), machine=m, outputs={}, running=[], pause_until=self.att['pause_until'],
                      failed=self.att['failed'], local_streak=self.att['local_streak'], cosma_streak=self.att['cosma_streak'])
        tdir, ldir = p.state/'tasks', Path(p.lock_dir)/'tasks'
        for name in sorted(os.listdir(tdir)) if tdir.is_dir() else []:     # consume finished tasks first
            if name.endswith('.json') and not self.running(name[:-5]):
                n = name[:-5]
                parts = n.split('_')
                self.consume(n, parts[-1], int(parts[0]), int(parts[1]) if len(parts) == 3 else None)
        running = sorted(n[:-5] for n in os.listdir(ldir) if n.endswith('.lock') and self.running(n[:-5])) \
            if ldir.is_dir() else []
        status['running'] = running
        n_compute = sum(1 for n in running if n.split('_')[-1] in COMPUTE)
        n_extract = sum(1 for n in running if n.endswith('_extract'))
        n_build = sum(1 for n in running if n.endswith(('_build', '_cosmasetup')))
        n_stage = sum(1 for n in running if n.endswith(('_membership', '_soap')))      # VR1
        n_verify = sum(1 for n in running if n.endswith('_verify'))                       # VR1 (G1: verify peak RSS 23 GiB)
        work_left, waiting = False, False

        def want(name):
            """True if `name` may be launched now; records waiting/failed state."""
            nonlocal waiting
            if name in running:
                waiting = True
                return False
            if self.L.get('serial_tasks') and (running or self.launched_any):
                waiting = True          # dry run: one task at a time (BB rule: at most 2 of our test processes)
                return False
            g = self.gate_of(name)
            if g == 'wait':
                waiting = True
            return g == 'ok'

        # ---- global: COSMA metadata of every output, then the stage-1 runner config
        setup_snaps = self.a.setup_snaps or self.snaps
        for s in setup_snaps:
            nm = self.task_name(s, None, 'cosmasetup')
            cs = S.read_json(p.out_state(s)/'cosma_setup.json') or {}
            if not cs.get('setup_complete'):            # VR1: hypernova-particle outputs have no top/stub
                work_left = True
                if want(nm):
                    waiting = True
                    if n_build < L['max_builds'] and not self.launched_this_tick:
                        self.launch(nm, [S.PROBE_PY, '-B', HERE/'s1_cosma.py', 'setup', '--plan', p.path, '--snap', s])
                        self.launched_this_tick = True
                        n_build += 1
        if not (p.runner_config.exists() and (p.receipts/'config.json').exists()):
            work_left = True
            nm = '0000_config'
            if all((S.read_json(p.out_state(s)/'cosma_setup.json') or {}).get('setup_complete') for s in p.outputs) \
                    and want(nm) and not self.launched_this_tick:
                waiting = True
                self.launch(nm, [S.PROD_PY, '-B', HERE/'s1_local.py', 'config', '--plan', p.path])
                self.launched_this_tick = True
            status['phase'] = 'setup'
            self.save()
            self.write_status(status)
            return work_left, waiting or bool(running)
        self.cfg = json.loads(p.runner_config.read_text())
        for s in setup_snaps:
            nm = self.task_name(s, None, 'setup')
            if not p.setup_receipt(s).exists():
                work_left = True
                if not self.staged(s):          # VR1: membership (and COSMA SOAP) whole-file staging first
                    if self.n_staged_open(exclude=s) >= L['max_staged_outputs']:
                        status.setdefault('staging_wait', []).append(s)
                        continue
                    pol = p.policy(s)
                    for kind, needed in (('membership', pol['membership'] == 'cosma'), ('soap', pol['soap'] == 'cosma')):
                        rec = S.read_json(p.membership_receipt(s) if kind == 'membership' else p.soap_receipt(s)) or {}
                        if not needed or rec.get('all_verified' if kind == 'membership' else 'verified'):
                            continue
                        sn = self.task_name(s, None, kind)
                        if want(sn) and not self.launched_this_tick and n_stage < L['max_stage_tasks'] \
                                and self.att['pause_until'] <= time.time() and m['busy_procs'] + 1 <= L['max_busy_procs']:
                            waiting = True
                            self.launch(sn, [S.PROBE_PY, '-B', HERE/'s1_cosma.py', kind, '--plan', p.path, '--snap', s])
                            self.launched_this_tick = True
                            n_stage += 1
                        elif sn in running or self.gate_of(sn) == 'wait' or self.att['pause_until'] > time.time():
                            waiting = True
                    continue
                if want(nm) and not self.launched_this_tick:
                    waiting = True
                    self.launch(nm, [S.PROD_PY, '-B', HERE/'s1_local.py', 'setup', '--plan', p.path, '--snap', s])
                    self.launched_this_tick = True
                continue
            pf = S.read_json(self.output_root(s)/'preflight.json') or {}
            nm = self.task_name(s, None, 'preflight')
            if not (pf.get('admitted') and pf.get('status') == 'INPUTS_PRESENT'):
                work_left = True
                if want(nm) and not self.launched_this_tick:
                    waiting = True
                    cmd, root = self.guarded(nm, self.pl('--snap', s, '--stage', 'preflight'), rss=4)
                    self.launch(nm, cmd, root)
                    self.launched_this_tick = True
        # ---- chunk states of every output with a catalogue (replica count over all outputs)
        states_all = {}
        for s in self.snaps:
            root = self.output_root(s)
            if (root/'catalogue.json').exists() and not (p.receipts/f'complete_{s:04d}.json').exists():
                n_files = json.loads((root/'catalogue.json').read_text())['n_files']
                files = list(self.a.files) if self.a.files is not None else list(range(n_files))
                states_all[s] = {f: self.chunk_state(s, f) for f in files}
        on_disk = ('processed', 'verified', 'verify_failed', 'INCONSISTENT')
        replicas = sum(1 for s, sts in states_all.items() if p.cosma_particles(s)            # VR1: COSMA replicas only
                       for v in sts.values() if v.startswith('built') or v in on_disk)
        # ---- per output
        for s in self.snaps:
            st = dict()
            status['outputs'][str(s)] = st
            root = self.output_root(s)
            if (p.receipts/f'complete_{s:04d}.json').exists():
                st['phase'] = 'complete'
                if self.inputs_to_delete(s):        # VR1: staged COSMA inputs deleted with receipts after the tail
                    work_left = True
                    st['phase'] = 'complete (deleting staged inputs)'
                    nm = self.task_name(s, None, 'inputsdel')
                    if want(nm) and not self.launched_this_tick:
                        waiting = True
                        self.launch(nm, [S.PROD_PY, '-B', HERE/'s1_local.py', 'inputs-delete', '--plan', p.path, '--snap', s])
                        self.launched_this_tick = True
                    elif nm in running:
                        waiting = True
                continue
            pf = S.read_json(root/'preflight.json') or {}
            if not (p.setup_receipt(s).exists() and pf.get('admitted')):
                st['phase'] = 'setup/preflight'
                work_left = True
                continue
            if not (root/'catalogue.json').exists():
                st['phase'] = 'catalogue'
                work_left = True
                nm = self.task_name(s, None, 'catalogue')
                args = ['--snap', s, '--stage', 'catalogue']
                if p.dry:
                    g = S.read_json(p.out_state(s)/'gate.json')
                    if g is None:
                        gn = self.task_name(s, None, 'gate')
                        if want(gn) and not self.launched_this_tick:
                            waiting = True
                            self.launch(gn, [S.PROD_PY, '-B', HERE/'s1_local.py', 'gate', '--plan', p.path,
                                             '--snap', s, '--file', p.dry['file']])
                            self.launched_this_tick = True
                        continue
                    args += ['--gate-ids'] + g['ids']
                if want(nm):
                    waiting = True
                    ok, why = self.admit_compute(m, n_compute, 'catalogue')
                    st['admission'] = why
                    if ok:
                        cmd, groot = self.guarded(nm, self.pl(*args))
                        self.launch(nm, cmd, groot)
                        self.launched_this_tick = True
                        n_compute += 1
                continue
            states = states_all.get(s)
            if states is None:
                # ST1 fix (2026-11-29, phase A crash KeyError 17): catalogue.json was written by a running catalogue
                # task after states_all was taken in this tick; its chunks are handled from the next tick on.
                st['phase'] = 'catalogue (finished during this tick)'
                work_left = True
                waiting = True
                continue
            st['chunks'] = {}
            for v in states.values():
                st['chunks'][v] = st['chunks'].get(v, 0) + 1
            st['phase'] = 'chunks'
            for f, v in states.items():
                if v in ('deleted', 'done'):            # VR1: 'done' = verified hypernova chunk
                    continue
                work_left = True
                names = {k: self.task_name(s, f, k) for k in KINDS}
                if v == 'INCONSISTENT':
                    self.att['failed'][self.task_name(s, f, 'chunk')] = 'INCONSISTENT receipts (STAGE1_PLAN.md section 6)'
                    continue
                if v == 'verify_failed':
                    self.att['failed'].setdefault(names['verify'], 'verification failed; replica kept for diagnosis')
                    continue
                if v == 'verified' and stop_rank >= KINDS.index('delete') and want(names['delete']):
                    waiting = True
                    self.launch(names['delete'], [S.PROD_PY, '-B', HERE/'s1_local.py', 'delete', '--plan', p.path,
                                                  '--snap', s, '--file', f])
                elif v == 'processed' and stop_rank >= KINDS.index('verify') and want(names['verify']):
                    waiting = True
                    # VR1: verification holds the catalogue CSR arrays (G1 0077: peak RSS 23.2 GiB for 70 s), so it is
                    # admitted like a compute task: at most limits.max_verifies at once, one launch per tick, the
                    # memory floor and the RSS budget with limits.verify_rss_gib, and the busy-process cap
                    vr = float(L.get('verify_rss_gib', 24.0))
                    why = []
                    if n_verify >= int(L.get('max_verifies', 2)):
                        why.append(f'verifies {n_verify} >= {L.get("max_verifies", 2)}')
                    if self.launched_this_tick:
                        why.append('one launch per tick')
                    if m['mem_avail_gib'] - vr < m['mem_floor_gib']:
                        why.append(f'memory {m["mem_avail_gib"]:.0f} - {vr:g} < {m["mem_floor_gib"]:.1f}')
                    if m['rss_ours_gib'] + vr > L['ours_rss_cap_gib']:
                        why.append(f'our RSS {m["rss_ours_gib"]:.0f} + {vr:g} > {L["ours_rss_cap_gib"]}')
                    if m['busy_procs'] + 1 > L['max_busy_procs']:
                        why.append(f'busy processes {m["busy_procs"]} + 1 > {L["max_busy_procs"]}')
                    st.setdefault('admission', {})[names['verify']] = why
                    if not why:
                        self.launch(names['verify'], [S.PROD_PY, '-B', HERE/'s1_local.py', 'verify', '--plan', p.path,
                                                      '--snap', s, '--file', f])
                        self.launched_this_tick = True
                        n_verify += 1
                elif v.startswith('built'):
                    for kind, flag in (('grid', '+gridded'), ('extract', '+extracted')):
                        if flag in v or stop_rank < KINDS.index(kind) or not want(names[kind]):
                            continue
                        waiting = True
                        ok, why = self.admit_compute(m, n_compute, kind, n_extract)
                        st.setdefault('admission', {})[names[kind]] = why
                        if ok:
                            cmd = self.pl('--snap', s, '--stage', 'extract', '--file', f) if kind == 'extract' else \
                                [S.PROD_PY, '-B', str(p.runner/'gas_grid.py'), '--config', str(p.runner_config),
                                 '--snap', s, '--stage', 'extract', '--file', f]
                            cmd, groot = self.guarded(names[kind], cmd)
                            self.launch(names[kind], cmd, groot)
                            self.launched_this_tick = True
                            n_compute += 1
                            n_extract += kind == 'extract'
            # builds: the next todo chunk in file order (one decision per output per tick)
            for f, v in states.items():
                if v != 'todo':
                    continue
                nm = self.task_name(s, f, 'build')
                if not want(nm):
                    continue
                if self.att['local_streak'] >= 3:
                    status['blocked'] = 'BLOCKED_LOCAL_IO'
                    break
                waiting = True
                if self.att['pause_until'] > time.time():
                    status['blocked'] = 'COSMA_PAUSE'
                    break
                need = (int(self.cfg_rows(s, f))*84)/2**30
                if n_build < L['max_builds'] and replicas + n_build < L['max_replicas'] and \
                        m['replica_free_gib'] - need >= L['replica_min_free_gib'] and \
                        m['mem_avail_gib'] - 4 >= m['mem_floor_gib'] and m['busy_procs'] + 1 <= L['max_busy_procs']:
                    cmd = [S.PROBE_PY, '-B', HERE/'s1_cosma.py', 'build', '--plan', p.path, '--snap', s, '--file', f]
                    if p.dry:
                        g = S.read_json(p.out_state(s)/'gate.json')
                        cmd += ['--rows', ','.join(f'{a}:{b}' for a, b in g['row_ranges'])]
                    self.launch(nm, cmd)
                    n_build += 1
                break
            # tail: the runner's own run_campaign --run (merge, grid merge, prepare, conservation check)
            if all(v in ('deleted', 'done') for v in states.values()):
                if self.a.files is not None or self.a.no_tail:
                    st['phase'] = 'chunks done (no tail requested)'
                    continue
                work_left = True
                nm = self.task_name(s, None, 'tail')
                done = self.tail_done(s)
                if done:
                    S.write_json(p.receipts/f'complete_{s:04d}.json', dict(utc=S.utc(), snapshot=s, products=done,
                                                                         tail_receipt=self.receipt(nm)))
                    st['phase'] = 'complete'
                elif want(nm):
                    waiting = True
                    st['phase'] = 'tail'
                    ok, why = self.admit_compute(m, n_compute, 'tail')
                    if sum(1 for n in running if n.endswith('_tail')) >= L['max_tails']:
                        ok, why = False, why + ['max_tails']
                    st['admission_tail'] = why
                    if ok:
                        td = p.get('tail_driver')
                        if td:
                            # ST1 (2026-11-29): the stage-0 lane driver (LAUNCH_stage0 lane_driver.py, hash-equal copy)
                            # runs the same seven run_campaign stage commands with the run_campaign skip rules, but
                            # merge and prepare through the F1 fast tools when FAST_READY.json allows. It guards
                            # every stage itself (guarded_run per stage), so no outer guarded_run here. The wrapper
                            # takes positional arguments, so this task's command line never holds the pair
                            # ('--snap', S) that lane_driver.other_runner_processes would take for a second tree.
                            # VR1: + machine-derived admission and the booking budgets for the lane driver
                            cmd = ['bash', str(HERE/'st1_tail.sh'), s, str(p.runner), str(p.runner_config),
                                   p['runner_receipt'], td['fast_dir'], S.PROD_PY, f'{m["mem_floor_gib"]:.2f}',
                                   f'{m["load_max"]:.1f}', f'{L["ours_rss_cap_gib"]:g}', str(L['max_busy_procs']),
                                   str(td.get('max_fast_procs', 4))]
                            self.launch(nm, cmd)
                        else:
                            cmd, groot = self.guarded(nm, [S.PROD_PY, '-B', str(p.runner/'run_campaign.py'), '--config',
                                                           str(p.runner_config), '--snapshots', s, '--run'])
                            self.launch(nm, cmd, groot)
                        self.launched_this_tick = True
                        n_compute += 1
                else:
                    st['phase'] = 'tail (running)' if nm in running else 'tail (failed)'
        status['replicas_on_disk'] = replicas
        status['n_compute_running'] = n_compute
        self.save()
        self.write_status(status)
        return work_left, waiting or bool(running)

    def cfg_rows(self, s, f):
        if s not in self.n_files:
            import h5py
            with h5py.File(self.p.stub(s), 'r') as s0:
                files = s0['Cells/Files/PartType0'][...]
                counts = s0['Cells/Counts/PartType0'][...]
            import numpy as np
            self.n_files[s] = np.bincount(files, weights=counts).astype(np.int64)
        return self.n_files[s][f]

    def tail_done(self, s):
        root = self.output_root(s)
        need = ['extraction_verification.json', 'gas_grid_verification.json', 'checkpoint_conservation.json',
                'radius_comparison.json', 'fitting_inputs.hdf5', 'gas_grid.hdf5', 'shell_sums.hdf5']
        if not all((root/n).exists() for n in need):
            return None
        ev = json.loads((root/'extraction_verification.json').read_text())
        gv = json.loads((root/'gas_grid_verification.json').read_text())
        if not (ev.get('passed') and gv.get('passed')):
            return None
        return {n: (root/n).stat().st_size for n in need}

    def write_status(self, status):
        try:
            S.write_json(self.p.state/'status.json', status)
        except OSError as exc:
            S.log_line(self.p.logs/'supervisor.jsonl', error='status write', detail=repr(exc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', required=True)
    ap.add_argument('--snaps', type=int, nargs='+')
    ap.add_argument('--setup-snaps', type=int, nargs='+', help='outputs to set up/preflight (default: --snaps)')
    ap.add_argument('--files', type=int, nargs='+')
    ap.add_argument('--no-tail', action='store_true')
    ap.add_argument('--stop-after', choices=KINDS, default=None)
    ap.add_argument('--retry-failed', action='store_true', help='clear failed marks and attempt counts first')
    ap.add_argument('--tick', type=float, default=30.)
    ap.add_argument('--max-hours', type=float, default=200.)
    a = ap.parse_args()
    plan = S.Plan(a.plan)
    if not S.on_host():
        print(f'refused: the supervisor runs on the plan host {plan["host"]}')
        return 4
    S.set_low_priority()
    signal.signal(signal.SIGTERM, _term)
    for d in (plan.state/'tasks', plan.receipts, plan.logs):
        d.mkdir(parents=True, exist_ok=True)
    try:
        with S.exclusive(plan.lock_dir, 'supervisor', what=f'{plan.path} {S.utc()}'):
            sup = Sup(plan, a)
            if a.retry_failed:
                sup.event(retry_failed=dict(sup.att['failed']))
                sup.att.update(failed={}, counts={}, wait_until={}, cosma_streak=0, local_streak=0, pause_until=0,
                               refunds={})
            sup.event(start=dict(argv=sys.argv[1:], pid=os.getpid()))
            # unfinished replicas of builds that are not running (stale): delete with receipts
            for s in a.snaps or plan.outputs:
                d = plan.snapdir(s)/f'swift_snapshot_{s:04d}'
                if d.is_dir():
                    for part in d.glob('*.partial'):
                        f = int(part.name.split('.')[-3])
                        if not sup.running(sup.task_name(s, f, 'build')):
                            sup.delete_partial(s, f)
                sup.delete_staging_partials(s)          # VR1
            t0 = time.time()
            final = 'RUNNING'
            while not STOP:
                work_left, active = sup.tick()
                if not work_left:
                    final = 'COMPLETE' if not a.stop_after else f'STOPPED_AFTER_{a.stop_after}'
                    break
                if not active:
                    st = S.read_json(plan.state/'status.json') or {}
                    final = st.get('blocked') or ('NEEDS_ATTENTION' if sup.att['failed'] else
                                                  (f'STOPPED_AFTER_{a.stop_after}' if a.stop_after else 'IDLE'))
                    break
                if time.time() - t0 > a.max_hours*3600:
                    final = 'MAX_HOURS'
                    break
                time.sleep(a.tick)
            if STOP:
                final = 'SIGTERM (running tasks continue in their own sessions)'
            sup.event(exit=final)
            sup.save()
            st = S.read_json(plan.state/'status.json') or {}
            st['supervisor_exit'] = final
            S.write_json(plan.state/'status.json', st)
            print(json.dumps(dict(exit=final, failed=sup.att['failed'])))
            return 0 if final.startswith(('COMPLETE', 'STOPPED')) else 6
    except S.LockHeld as exc:
        print(json.dumps(dict(refused=str(exc))))
        return S.EXIT_LOCKED


if __name__ == '__main__':
    sys.exit(main())
