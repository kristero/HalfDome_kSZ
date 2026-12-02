"""Lane driver: one fullsnap_production_v2 output (one snapshot) through the run_campaign stage chain, stage by stage.

BB VR1_fgas8_leukermeer_route, 2026-12-02: copy of FT2_fast_tools_v2_enable/code/lane_driver.py (sha256 d7af0929...) with
the maas constants generalised: the memory floor and load limit come from the machine with guarded_run's rule
(--floor-gib, default max(5 GiB, 0.12 x MemTotal); --load-max, default 0.75 x cpus), the RSS budget of all our processes is
--budget-gib (plan ours_rss_cap_gib; default 112 = AK/AH), and the fast-tool worker choice also respects the booking cap
--max-busy-procs (busy processes of ours: every python process except supervisors, status writers, task wrappers, guards and
lane drivers). The nice-19 check applies on every host. Stage commands, skip rules and fast-path rules are unchanged.

BB FT2_fast_tools_v2_enable, 2026-12-02: copy of LAUNCH_stage0/code/lane_driver.py (sha256 e473723e...) with two changes
(SP_stackstats_speedupc_check must-change 1): (a) the duplicate-process guard also recognises the v2 fast-tool CLI
(fast_tools_cli_v2.py), (b) --fast-dir defaults to W/fast_tools_v2 (F1 fast merge + SP fast rest of prepare). Nothing else.

BB LAUNCH_stage0, 2026-11-26. NEW file. It never edits runner files; every product is written by the runner's own stage
commands (or by the BB F1 fast tools, which write the same completion markers).

Usage (on maas, detached):
  setsid nohup nice -n 19 $PY -B lane_driver.py --runner $R/code/fullsnap_production_v2 --snap S \
      > $R/logs/drivers/lane_S.out 2>&1 < /dev/null &
Stop a lane cleanly: kill -TERM <driver pid> (the driver stops its running stage's process group, then exits).
Restart: the same command. Finished work is reused (see 2.).

For its snapshot S the driver
 1. takes the seven stage commands printed by `run_campaign.py --config C --snapshots S --plan` (catalogue, extract,
    merge, grid, grid_merge, prepare, cleanup), checks their order and form, and runs them in that order;
 2. before each stage applies the checks of `run_campaign.py --run` with the same expressions (runner modules imported
    read-only): catalogue/extract/merge are skipped when extraction_verification.json passed for the current identity and
    the shell_sums.hdf5 hash; grid/grid_merge when gas_grid_verification.json passed for the current grid identity and the
    gas_grid.hdf5 hash; every stage that runs needs the preflight admission (admitted, current identity, no missing
    membership); catalogue/extract need the disk admission, grid the grid disk admission; extract needs one gate receipt.
    Two restart skips are added (run_campaign reruns these stages): prepare is skipped when radius_comparison.json matches
    the current fitting_inputs.hdf5, raw, catalogue and prepare-code hashes (and stack_statistics.hdf5); cleanup when
    checkpoint_conservation.json passed for the current raw, source and prepared hashes;
 3. runs each stage under the runner's guarded_run.py (nice 19, process-tree RSS stop, one JSON receipt per stage in
    R/logs/lane_S/); a guarded_run admission refusal (load/memory) is retried every 10 min;
 4. at merge and prepare reads FAST_READY.json (default W/fast_tools_v2/FAST_READY.json since FT2):
      ready == true  -> the fast CLI (fast_merge / prepare_parallel) with --procs 4 when the RAM/load admission allows the
                        extra processes, else 2 or 1 (rule in choose_procs);
      ready != true  -> the standard stage command;
      file absent    -> poll every 10 min for up to 2 h, then the standard stage.
    A failed fast stage falls back to the standard stage, unless it left a merged product without a passing verification
    (then the lane stops, as LAUNCH_PLAN section 5 prescribes);
 5. logs every decision to R/logs/drivers/lane_S.log and keeps R/logs/drivers/lane_S_status.json (state, stage, path
    used, receipts).
"""
import argparse
import hashlib
import json
import math
import os
import random
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

STAGES = ('catalogue', 'extract', 'merge', 'grid', 'grid_merge', 'prepare', 'cleanup')
EXPECTED = (('pipeline.py', 'catalogue'), ('pipeline.py', 'extract'), ('pipeline.py', 'merge'),
            ('gas_grid.py', 'extract'), ('gas_grid.py', 'merge'), ('pipeline.py', 'prepare'),
            ('cleanup_checkpoints.py', None))
FAST_TOOL = dict(merge='fast_merge', prepare='prepare_parallel')
# Process names of the fast-tool CLIs (F1 fast_tools: fast_tools_cli.py; SP fast_tools_v2 wrappers exec fast_tools_cli_v2.py).
FAST_CLI_NAMES = ('fast_tools_cli.py', 'fast_tools_cli_v2.py')
# Memory per worker / main process (GiB) used when FAST_READY.json gives none: the L2p8 pilot tools these were ported
# from (AW fastmerge README: worker 3.55, main 0.56 GiB; AW PREPARE.md: basis worker 2.04, main 1.78 GiB), rounded up.
DEFAULT_MEM = dict(fast_merge=(3.6, 1.0), prepare_parallel=(2.1, 1.8))
FLOOR_GiB = 22.4        # maas value; VR1: replaced at start-up by --floor-gib (default: guarded_run rule on this machine)
MARGIN_GiB = 20.0       # extra free RAM required above the floor before adding fast-tool workers
LOAD_MAX = 36.0         # maas value; VR1: replaced by --load-max (default 0.75 x cpus, guarded_run's own limit)
BUDGET_GiB = 112.0      # AK/AH budget for all our processes together; VR1: replaced by --budget-gib
MAX_BUSY = None         # VR1: booking cap on busy processes of ours (--max-busy-procs; None = no cap)
IDLE_MARKERS = ('s1_supervisor.py', 'st1_status_writer.py', 's1_task.py', 'guarded_run.py', 'lane_driver.py')
TRANSIENT = ('Insufficient node-local scratch', 'Available memory', 'Shared-node memory/load admission guard')


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str)+'\n')
    tmp.replace(path)


class Stop(Exception):
    """The lane stops; the reason is recorded and a restart is manual."""


class Driver:
    def __init__(self, a):
        self.a = a
        self.runner = a.runner.resolve()
        self.config = (a.config or self.runner/'config.json').resolve()
        self.python = a.python
        sys.path.insert(0, str(self.runner))
        import pipeline
        import gas_grid
        if Path(pipeline.__file__).resolve().parent != self.runner:
            raise SystemExit(f'imported pipeline from {pipeline.__file__}, expected {self.runner}')
        self.P, self.G = pipeline, gas_grid
        self.cfg = pipeline.load_config(self.config)
        self.snap = a.snap
        self.root = pipeline.output(self.cfg, self.snap)
        out = Path(self.cfg['output_root'])
        self.guard_logs = out/'logs'/f'lane_{self.snap}'
        self.drv = out/'logs'/'drivers'
        self.guard_logs.mkdir(parents=True, exist_ok=True)
        self.drv.mkdir(parents=True, exist_ok=True)
        tag = '_dryrun' if a.dry_run else ''
        self.log_path = self.drv/f'lane_{self.snap}{tag}.log'
        self.status_path = self.drv/f'lane_{self.snap}{tag}_status.json'
        self.pid_path = self.drv/f'lane_{self.snap}.pid'
        self.fast_dir = a.fast_dir
        self.child = None
        old = json.loads(self.status_path.read_text()) if self.status_path.exists() else {}
        previous = list(old.get('previous_runs', []))
        if old:
            previous.append(dict({k: old.get(k) for k in ('driver_pid', 'started_utc', 'updated_utc', 'state', 'stop_reason', 'current_stage')},
                                 paths={k: v.get('path') for k, v in (old.get('stages') or {}).items()}))
        self.status = dict(lane=f'lane_{self.snap}', snapshot=self.snap, host=socket.gethostname(), driver_pid=os.getpid(),
                           started_utc=utc(), runner=str(self.runner), config=str(self.config),
                           config_sha256=sha_file(self.config), output=str(self.root), fast_ready_flag=str(self.fast_dir/'FAST_READY.json'),
                           guard_logs=str(self.guard_logs), driver_log=str(self.log_path),
                           restart_command=' '.join(shlex.quote(x) for x in self.restart_argv()),
                           state='STARTING', current_stage=None, stages={}, previous_runs=previous[-20:])

    # ------------------------------------------------------------------ bookkeeping
    def restart_argv(self):
        argv = ['setsid', 'nohup', 'nice', '-n', '19', self.python, '-B', str(Path(__file__).resolve()),
                '--runner', str(self.runner), '--snap', str(self.snap)]
        if self.a.config:
            argv += ['--config', str(self.config)]
        for k in ('fast_dir', 'rss_stop_gib', 'fast_wait_s', 'fast_poll_s', 'admission_wait_s', 'retry_wait_s', 'max_retries',
                  'max_fast_procs', 'fast_rss_cap_gib', 'receipt', 'floor_gib', 'load_max', 'budget_gib', 'max_busy_procs'):
            if getattr(self.a, k) is None:
                continue
            argv += [f"--{k.replace('_', '-')}", str(getattr(self.a, k))]
        return argv

    def log(self, msg):
        line = f'{utc()} lane_{self.snap} {msg}'
        with open(self.log_path, 'a') as f:
            f.write(line+'\n')
        print(line, flush=True)

    def save(self, **kw):
        self.status.update(kw, updated_utc=utc())
        write_json(self.status_path, self.status)

    def stage_record(self, stage, **kw):
        rec = self.status['stages'].setdefault(stage, {})
        rec.update(kw)
        self.save()
        return rec

    # ------------------------------------------------------------------ start-up checks
    def check_runner(self):
        receipts = sorted((self.runner/'receipts').glob('runner_*.sha256'))
        receipt = self.runner/'receipts'/self.a.receipt
        if not receipt.exists():
            raise Stop(f'runner receipt {receipt} missing (present: {[p.name for p in receipts]})')
        bad = []
        for line in receipt.read_text().splitlines():
            digest, name = line.split(None, 1)
            if sha_file(self.runner/name.strip()) != digest:
                bad.append(name.strip())
        if bad:
            raise Stop(f'runner files differ from {receipt.name}: {bad}')
        return dict(receipt=receipt.name, receipt_sha256=sha_file(receipt), files=len(receipt.read_text().splitlines()))

    def our_processes(self):
        import psutil
        me = os.getpid()
        mine = set(p.pid for p in psutil.Process(me).children(recursive=True)) | {me}
        uid = os.getuid()
        out = []
        for p in psutil.process_iter(['pid', 'uids', 'cmdline', 'memory_info']):
            try:
                if p.info['uids'].real != uid:
                    continue
                out.append((p.info['pid'], p.info['cmdline'] or [], p.info['memory_info'].rss if p.info['memory_info'] else 0,
                            p.info['pid'] in mine))
            except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
                continue
        return out

    def other_runner_processes(self):
        """Processes of ours, outside this driver's tree, that work on this snapshot (a second tree must never run)."""
        s = str(self.snap)
        found = []
        for pid, cmd, _, mine in self.our_processes():
            if mine or not cmd:
                continue
            text = ' '.join(cmd)
            if 'lane_driver.py' in text and ('--snap', s) in zip(cmd, cmd[1:]):
                found.append((pid, text[:200]))
            elif any(str(self.runner/x) in text for x in ('pipeline.py', 'gas_grid.py', 'cleanup_checkpoints.py', 'run_campaign.py')) \
                    and (('--snap', s) in zip(cmd, cmd[1:]) or f'--snap {s} ' in text+' '):
                found.append((pid, text[:200]))
            elif any(n in text for n in FAST_CLI_NAMES) and ('--snapshot', s) in zip(cmd, cmd[1:]):
                found.append((pid, text[:200]))
        return found

    # ------------------------------------------------------------------ plan
    def plan(self):
        cmd = [self.python, '-B', str(self.runner/'run_campaign.py'), '--config', str(self.config),
               '--snapshots', str(self.snap), '--plan']
        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(self.runner))
        if res.returncode:
            raise Stop(f'run_campaign --plan failed: {res.stderr[-2000:]}')
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
        if not lines or not lines[-1].startswith('Plan only'):
            raise Stop(f'unexpected plan output: {res.stdout[-2000:]}')
        cmds = [shlex.split(ln) for ln in lines[:-1]]
        if len(cmds) != len(STAGES):
            raise Stop(f'plan has {len(cmds)} commands, expected {len(STAGES)}')
        for c, (script, stage) in zip(cmds, EXPECTED):
            ok = (len(c) > 3 and c[1] == '-B' and Path(c[2]).name == script and Path(c[2]).resolve().parent == self.runner
                  and c[c.index('--snap')+1] == str(self.snap) and c[c.index('--config')+1] == str(self.config)
                  and (stage is None or c[c.index('--stage')+1] == stage))
            if not ok:
                raise Stop(f'plan command does not match {script} {stage}: {c}')
        if self.cfg.get('retain_file_checkpoints', False) and '--verify-only' not in cmds[-1]:
            raise Stop('retain_file_checkpoints is true but the cleanup command lacks --verify-only')
        return dict(zip(STAGES, cmds)), cmd

    # ------------------------------------------------------------------ run_campaign checks (same expressions)
    def ident(self):
        return self.P.identity(self.cfg, self.snap)[0]

    def merged_verified(self):
        root = self.root
        if not (root/'extraction_verification.json').exists():
            return False
        qa = json.loads((root/'extraction_verification.json').read_text())
        meta = json.loads((root/'catalogue.json').read_text())
        return bool(qa['passed'] and meta['identity'] == self.ident() and qa['merged_sha256'] == self.P.sha(root/'shell_sums.hdf5'))

    def grid_verified(self):
        root = self.root
        if not (root/'gas_grid_verification.json').exists():
            return False
        gqa = json.loads((root/'gas_grid_verification.json').read_text())
        return bool(gqa['passed'] and gqa['identity'] == self.G.grid_identity(self.cfg, self.snap)[0]
                    and gqa['merged_sha256'] == self.P.sha(root/'gas_grid.hdf5'))

    def admission_checks(self, stage):
        root = self.root
        admission = json.loads((root/'preflight.json').read_text())
        if (not admission.get('admitted', False) or admission['identity'] != self.ident() or admission['missing_membership']):
            raise Stop('Run a current, successful metadata/catalogue preflight first')
        estimate = 2*(admission['uncompressed_sums_GiB']+admission['uncompressed_histograms_GiB'])
        if stage in ('catalogue', 'extract') and shutil.disk_usage(root).free/2**30 < estimate+5:
            raise Stop(f'Insufficient disk: conservative admission requires {estimate+5:.1f} GiB free')
        if stage == 'grid':
            n_grid, folds = self.G.preset(self.cfg['gas_grid'], json.loads((root/'catalogue.json').read_text())['box_cmpc'])
            grid_gib = ((admission['n_files']+1)*len(self.G.SELECTIONS)*len(self.G.FIELDS)*len(folds)*2*n_grid**3*8/2**30)
            if shutil.disk_usage(root).free/2**30 < grid_gib+5:
                raise Stop(f'Insufficient disk for the gas grid: {grid_gib+5:.1f} GiB free required')
        if stage == 'extract':
            gates = [r for r in (json.loads(p.read_text()) for p in (root/'files').glob('file_*.json'))
                     if r['identity'] == admission['identity'] and r['n_halo_parts'] > 0]
            if not gates:
                raise Stop('Run and inspect one full-census --stage extract --file N gate first; see README')
        return admission

    def merge_done(self):
        root = self.root
        if (root/'extraction_verification.json').exists():
            qa = json.loads((root/'extraction_verification.json').read_text())
            if qa['passed'] and qa['merged_sha256'] == self.P.sha(root/'shell_sums.hdf5'):
                return True
        return False

    def prepare_done(self):
        root = self.root
        need = ['radius_comparison.json', 'fitting_inputs.hdf5', 'extraction_verification.json', 'catalogue.npz']
        if not all((root/n).exists() for n in need):
            return False, 'products missing'
        r = json.loads((root/'radius_comparison.json').read_text())
        qa = json.loads((root/'extraction_verification.json').read_text())
        checks = dict(fitting_inputs=r.get('fitting_inputs_sha256') == self.P.sha(root/'fitting_inputs.hdf5'),
                      raw=r.get('raw_sha256') == qa['merged_sha256'],
                      catalogue=r.get('catalogue_sha256') == self.P.sha(root/'catalogue.npz'),
                      code=all(r.get('code_sha256', {}).get(n) == sha_file(self.runner/n)
                               for n in ('prepare_inputs.py', 'truncation.py', 'postrules.py')))
        ss = ((r.get('stacking') or {}).get('stack_statistics') or {})
        if ss:
            checks['stack_statistics'] = (root/ss['file']).exists() and ss.get('sha256') == self.P.sha(root/ss['file'])
        return all(checks.values()), checks

    def cleanup_done(self):
        root = self.root
        p = root/'checkpoint_conservation.json'
        if not p.exists() or not (root/'radius_comparison.json').exists():
            return False, 'products missing'
        rec = json.loads(p.read_text())
        qa = json.loads((root/'extraction_verification.json').read_text())
        prepared = json.loads((root/'radius_comparison.json').read_text())
        checks = dict(passed=bool(rec.get('passed')), raw=rec.get('raw_sha256') == qa['merged_sha256'],
                      sources=rec.get('source_sha256') == qa['sources'],
                      prepared=rec.get('prepared_sha256') == prepared['fitting_inputs_sha256'])
        return all(checks.values()), checks

    def orphan_check(self, stage):
        """LAUNCH_PLAN section 5: a merged product without its passing verification stops the lane (manual handling)."""
        root = self.root
        if stage == 'merge' and (root/'shell_sums.hdf5').exists():
            vp = root/'extraction_verification.json'
            if not vp.exists():
                raise Stop('shell_sums.hdf5 exists without extraction_verification.json (merge killed after the rename): '
                           'record sha256/size/date in logs/deleted_<date>.txt, delete it, restart the lane (LAUNCH_PLAN 5)')
            qa = json.loads(vp.read_text())
            if not qa['passed']:
                raise Stop('SOAP aperture gate failed (extraction_verification.json passed=false): stop, keep everything, report')
        if stage == 'grid_merge' and (root/'gas_grid.hdf5').exists() and not (root/'gas_grid_verification.json').exists():
            raise Stop('gas_grid.hdf5 exists without gas_grid_verification.json: handle as LAUNCH_PLAN 5, then restart')

    # ------------------------------------------------------------------ fast tools
    def fast_choice(self, stage):
        tool = FAST_TOOL[stage]
        flag = self.fast_dir/'FAST_READY.json'
        waited = 0
        while not flag.exists():
            if waited >= self.a.fast_wait_s:
                return None, f'FAST_READY.json absent after {waited} s (polled every {self.a.fast_poll_s} s): standard stage'
            self.stage_record(stage, state='WAITING_FAST_READY', fast_wait_s=waited)
            self.save(state='WAITING_FAST_READY')
            self.log(f'{stage}: FAST_READY.json absent, waiting ({waited} s of {self.a.fast_wait_s} s)')
            time.sleep(self.a.fast_poll_s)
            waited += self.a.fast_poll_s
        try:
            flag_text = flag.read_text()
            d = json.loads(flag_text)
        except Exception as exc:              # noqa: BLE001
            return None, f'FAST_READY.json unreadable ({exc!r}): standard stage'
        info = dict(flag_sha256=hashlib.sha256(flag_text.encode()).hexdigest(), waited_s=waited, flag=d)
        if d.get('ready') is not True:
            return None, f"FAST_READY.json ready={d.get('ready')!r} (waited {waited} s): standard stage"
        for key in ('tools', 'per_tool'):
            t = d.get(key)
            if isinstance(t, dict) and isinstance(t.get(tool), dict) and t[tool].get('ready') is False:
                return None, f'FAST_READY.json {key}.{tool}.ready=false: standard stage'
        tools_dir = Path(d.get('tools_dir') or self.fast_dir)
        exe = tools_dir/tool
        sums = tools_dir/'SHA256SUMS'
        if not exe.exists() or not sums.exists():
            return None, f'{exe} or {sums} missing: standard stage'
        bad = []
        for line in sums.read_text().splitlines():
            if not line.strip():
                continue
            digest, name = line.split(None, 1)
            name = name.strip().lstrip('*')
            if not (tools_dir/name).exists() or sha_file(tools_dir/name) != digest:
                bad.append(name)
        if bad:
            return None, f'fast tools differ from their SHA256SUMS ({bad}): standard stage'
        want = d.get('sha256sums_sha256') or d.get('SHA256SUMS_sha256')
        if want and sha_file(sums) != want:
            return None, 'SHA256SUMS hash differs from FAST_READY.json: standard stage'
        info.update(exe=str(exe), tools_dir=str(tools_dir), sha256sums_sha256=sha_file(sums))
        return info, f'FAST_READY.json ready=true (waited {waited} s)'

    def memory_figures(self, tool, d):
        worker, main = DEFAULT_MEM[tool]
        source = 'default (AW L2p8 pilot tools)'
        for key in ('rss_GiB_per_proc', 'worker_rss_GiB'):
            v = d.get(key)
            v = v.get(tool) if isinstance(v, dict) else v
            if isinstance(v, (int, float)) and v > 0:
                worker, source = float(v), f'FAST_READY.json:{key}'
        for key in ('main_rss_GiB',):
            v = d.get(key)
            v = v.get(tool) if isinstance(v, dict) else v
            if isinstance(v, (int, float)) and v > 0:
                main = float(v)
        t = (d.get('tools') or {}).get(tool) if isinstance(d.get('tools'), dict) else None
        if isinstance(t, dict):
            if isinstance(t.get('worker_rss_GiB'), (int, float)):
                worker, source = float(t['worker_rss_GiB']), f'FAST_READY.json:tools.{tool}.worker_rss_GiB'
            if isinstance(t.get('main_rss_GiB'), (int, float)):
                main = float(t['main_rss_GiB'])
        return worker, main, source

    def reservation_dir(self):
        d = self.drv/'fast_reservations'
        d.mkdir(exist_ok=True)
        return d

    def other_reservations(self):
        """Fast-tool reservations of the other lanes whose drivers live (removed by each driver when its fast stage ends)."""
        import psutil
        out = []
        for p in self.reservation_dir().glob('lane_*.json'):
            if p.name == f'lane_{self.snap}.json':
                continue
            try:
                r = json.loads(p.read_text())
                if psutil.pid_exists(int(r['driver_pid'])):
                    out.append(r)
            except Exception:          # noqa: BLE001
                continue
        return out

    def choose_procs(self, tool, d):
        """--procs 4 only when RAM and load admit the extra workers, else 2, else 1.

        p workers are admitted when (i) MemAvailable - Rm - (p w + m) >= FLOOR + MARGIN, (ii) the RSS of all our processes
        + Rm + (p w + m) <= BUDGET (AK/AH 112 GiB), (iii) load1 + Rl + (p - 1) < LOAD_MAX (the lane already counts as one
        busy process; the main process mostly waits). w, m = worker and main RSS (memory_figures). Rm, Rl = memory bound and
        extra workers reserved by other lanes in the last 300 s (not yet visible in RSS or in the 1-min load). A random
        0-30 s delay first makes simultaneous decisions of two lanes unlikely; the choice is then reserved."""
        import psutil
        time.sleep(random.uniform(0, 30))
        worker, main, source = self.memory_figures(tool, d)
        now = time.time()
        recent = [r for r in self.other_reservations() if now-float(r.get('epoch', 0)) < 300]
        rm = sum(float(r.get('bound_GiB', 0)) for r in recent)
        rl = sum(max(0, int(r.get('procs', 1))-1) for r in recent)
        avail = psutil.virtual_memory().available/2**30
        load = os.getloadavg()[0]
        procs_now = self.our_processes()
        ours = sum(rss for _, _, rss, _ in procs_now)/2**30
        # VR1: busy processes of ours (python, not a waiting wrapper); this lane's running stage is not yet started
        busy = sum(1 for _, cmd, _, _ in procs_now if cmd and 'python' in os.path.basename(cmd[0])
                   and not any(m in ' '.join(cmd) for m in IDLE_MARKERS))
        tried = []
        chosen = 1
        for p in [q for q in (4, 2, 1) if q <= max(1, self.a.max_fast_procs)]:
            bound = p*worker+main
            ok = dict(mem=avail-rm-bound >= FLOOR_GiB+MARGIN_GiB, budget=ours+rm+bound <= BUDGET_GiB,
                      load=load+rl+(p-1) < LOAD_MAX)
            if MAX_BUSY is not None:          # VR1: booking cap (p workers + 1 main process)
                ok['booking'] = busy+rl+p+1 <= MAX_BUSY
            tried.append(dict(procs=p, bound_GiB=round(bound, 2), **ok))
            if p == 1 or all(ok.values()):
                chosen = p
                break
        bound = chosen*worker+main
        rss_stop = min(self.a.fast_rss_cap_gib, max(self.a.rss_stop_gib, math.ceil(1.25*bound)))
        write_json(self.reservation_dir()/f'lane_{self.snap}.json',
                   dict(lane=self.snap, driver_pid=os.getpid(), tool=tool, procs=chosen, bound_GiB=round(bound, 2),
                        epoch=time.time(), utc=utc()))
        return chosen, rss_stop, dict(mem_available_GiB=round(avail, 1), load1=load, our_rss_GiB=round(ours, 2),
                                      busy_procs=busy, max_busy_procs=MAX_BUSY, floor_GiB=round(FLOOR_GiB, 2),
                                      load_max=LOAD_MAX, budget_GiB=BUDGET_GiB,
                                      reserved_recent_GiB=round(rm, 2), reserved_recent_extra_procs=rl,
                                      worker_GiB=worker, main_GiB=main, memory_source=source, tried=tried,
                                      rss_stop_gib=rss_stop)

    def release_reservation(self):
        try:
            (self.reservation_dir()/f'lane_{self.snap}.json').unlink()
        except FileNotFoundError:
            pass

    # ------------------------------------------------------------------ running
    def run_guarded(self, stage, label, command, rss_stop):
        gcmd = [self.python, '-B', str(self.runner/'guarded_run.py'), '--log-root', str(self.guard_logs),
                '--rss-stop-gib', f'{rss_stop:g}', '--'] + list(command)
        waited = 0
        while True:
            before = {p.name for p in self.guard_logs.glob('*.json')}
            stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
            out_path = self.drv/f'lane_{self.snap}_{label}_{stamp}.out'
            started = time.time()
            self.log(f'{stage}: start [{label}] rss_stop={rss_stop:g} GiB: {" ".join(command)}')
            with open(out_path, 'wb') as fh:
                self.child = subprocess.Popen(gcmd, stdout=fh, stderr=subprocess.STDOUT, cwd=str(self.runner))
                self.stage_record(stage, child_pid=self.child.pid, state='RUNNING', label=label, start_utc=utc(),
                                  command=command, guarded_out=str(out_path))
                self.save(state='RUNNING', current_stage=stage)
                rc = self.child.wait()
                self.child = None
            receipt = None
            for name in sorted({p.name for p in self.guard_logs.glob('*.json')}-before):
                try:
                    d = json.loads((self.guard_logs/name).read_text())
                except Exception:          # noqa: BLE001
                    continue
                if d.get('command') == list(command):
                    receipt = dict(d, file=str(self.guard_logs/name))
            text = out_path.read_text(errors='replace')[-6000:]
            if receipt is None and 'admission guard' in text:
                if waited >= self.a.admission_wait_s:
                    raise Stop(f'{stage}: guarded_run admission refused for {waited} s (load/memory); restart later')
                self.log(f'{stage}: guarded_run admission refused (load/memory); retry in {self.a.fast_poll_s} s')
                self.save(state='WAITING_ADMISSION')
                time.sleep(self.a.fast_poll_s)
                waited += self.a.fast_poll_s
                continue
            stage_log = ''
            if receipt:
                lp = Path(receipt['file']).with_suffix('.log')
                if lp.exists():
                    with open(lp, 'rb') as f:
                        f.seek(max(0, lp.stat().st_size-6000))
                        stage_log = f.read().decode(errors='replace')
            return dict(rc=rc, receipt=receipt, out=str(out_path), wall_s=round(time.time()-started, 1),
                        admission_wait_s=waited, tail=(stage_log or text)[-1500:])

    def summary(self, res):
        r = res.get('receipt') or {}
        return dict(rc=res['rc'], guard_stop=r.get('guard_stop'), peak_RSS_GiB=r.get('peak_RSS_GiB'), seconds=r.get('seconds'),
                    guard_receipt=r.get('file'), guarded_out=res['out'], admission_wait_s=res['admission_wait_s'])

    def run_standard(self, stage, command, label='standard'):
        tries = 0
        while True:
            if stage in ('merge', 'grid_merge'):
                self.orphan_check(stage)
            res = self.run_guarded(stage, label if not tries else f'{label}_retry{tries}', command, self.a.rss_stop_gib)
            summ = self.summary(res)
            attempts = self.status['stages'][stage].setdefault('attempts', [])
            attempts.append(dict(path=label, end_utc=utc(), **summ))
            self.save()
            if res['rc'] == 0:
                return summ
            transient = (summ['guard_stop'] == 'machine_memory_floor' or any(t in res['tail'] for t in TRANSIENT))
            if transient and tries < self.a.max_retries:
                tries += 1
                self.log(f'{stage}: transient failure (rc {res["rc"]}, guard_stop {summ["guard_stop"]}); retry {tries} in {self.a.retry_wait_s} s')
                self.save(state='WAITING_RETRY')
                time.sleep(self.a.retry_wait_s)
                continue
            raise Stop(f'{stage} failed: rc {res["rc"]}, guard_stop {summ["guard_stop"]}; tail: {res["tail"][-600:]}')

    def run_fast(self, stage, info):
        tool = FAST_TOOL[stage]
        procs, rss_stop, adm = self.choose_procs(tool, info['flag'])
        command = ['bash', info['exe'], '--root', str(Path(self.cfg['output_root']).resolve()), '--snapshot', str(self.snap),
                   '--procs', str(procs), '--runner', str(self.runner), '--config', str(self.config)]
        self.stage_record(stage, fast_admission=adm, procs=procs)
        self.log(f'{stage}: fast path {tool} --procs {procs} (admission {adm["tried"]}; worker {adm["worker_GiB"]} GiB from {adm["memory_source"]})')
        try:
            res = self.run_guarded(stage, f'fast_{tool}_p{procs}', command, rss_stop)
        finally:
            self.release_reservation()
        summ = self.summary(res)
        tool_receipt = Path(self.cfg['output_root'])/'logs'/'fast_tools'/f'{self.snap:04d}_{tool}.json'
        summ['tool_receipt'] = str(tool_receipt) if tool_receipt.exists() else None
        attempts = self.status['stages'][stage].setdefault('attempts', [])
        attempts.append(dict(path=f'fast:{tool}', procs=procs, end_utc=utc(), **summ))
        self.save()
        return res['rc'] == 0, summ, res

    def stage(self, stage, command, flags):
        rec = self.stage_record(stage, state='CHECKING', check_utc=utc())
        if flags['merged_verified'] and stage in ('catalogue', 'extract', 'merge'):
            self.log(f'{stage}: skipped (merge verified, as run_campaign)')
            return self.stage_record(stage, state='SKIPPED_VERIFIED', path='skipped: merge verified (run_campaign rule)', end_utc=utc())
        if flags['grid_verified'] and stage in ('grid', 'grid_merge'):
            self.log(f'{stage}: skipped (grid verified, as run_campaign)')
            return self.stage_record(stage, state='SKIPPED_VERIFIED', path='skipped: grid verified (run_campaign rule)', end_utc=utc())
        self.admission_checks(stage)
        if stage == 'merge' and self.merge_done():
            self.log('merge: skipped (verification passed and hash matches, as run_campaign)')
            return self.stage_record(stage, state='SKIPPED_VERIFIED', path='skipped: merge verification matches', end_utc=utc())
        if stage == 'prepare':
            done, checks = self.prepare_done()
            if done:
                self.log(f'prepare: skipped (radius_comparison.json matches current products: {checks})')
                return self.stage_record(stage, state='SKIPPED_VERIFIED', path='skipped: prepare products verified', checks=checks, end_utc=utc())
        if stage == 'cleanup':
            done, checks = self.cleanup_done()
            if done:
                self.log(f'cleanup: skipped (checkpoint_conservation.json passed for current hashes: {checks})')
                return self.stage_record(stage, state='SKIPPED_VERIFIED', path='skipped: conservation verified', checks=checks, end_utc=utc())
        if stage in FAST_TOOL:
            if stage == 'merge':
                self.orphan_check('merge')
            info, why = self.fast_choice(stage)
            self.stage_record(stage, fast_decision=why, fast_info={k: v for k, v in (info or {}).items() if k != 'flag'},
                              fast_flag=(info or {}).get('flag'))
            self.log(f'{stage}: {why}')
            if info is not None:
                ok, summ, res = self.run_fast(stage, info)
                if ok:
                    if stage == 'merge' and not self.merge_done():
                        raise Stop('fast merge returned 0 but the merge verification does not match shell_sums.hdf5')
                    if stage == 'prepare' and not self.prepare_done()[0]:
                        raise Stop(f'prepare_parallel returned 0 but the prepare products do not verify: {self.prepare_done()[1]}')
                    self.log(f'{stage}: done by fast path ({summ})')
                    return self.stage_record(stage, state='DONE', path=f'fast:{FAST_TOOL[stage]}', end_utc=utc(), **summ)
                self.log(f'{stage}: fast path failed (rc {summ["rc"]}, guard_stop {summ["guard_stop"]}); tail: {res["tail"][-400:]!r}')
                self.orphan_check(stage)          # stops the lane on a merged product without passing verification
                self.log(f'{stage}: falling back to the standard stage')
                summ = self.run_standard(stage, command, label='standard_after_fast_failure')
                return self.stage_record(stage, state='DONE', path='standard (fallback after fast failure)', end_utc=utc(), **summ)
            summ = self.run_standard(stage, command)
            return self.stage_record(stage, state='DONE', path='standard', end_utc=utc(), **summ)
        summ = self.run_standard(stage, command)
        if stage == 'merge' and not self.merge_done():
            raise Stop('merge returned 0 but its verification does not match')
        return self.stage_record(stage, state='DONE', path='standard', end_utc=utc(), **summ)

    def stop_children(self, *_):
        """SIGTERM/SIGINT: stop the running stage (its own process group, made by guarded_run), then exit."""
        import psutil
        self.log('signal received: stopping the running stage')
        if self.child is not None and self.child.poll() is None:
            try:
                for p in psutil.Process(self.child.pid).children(recursive=False):
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                time.sleep(10)
                self.child.terminate()
            except psutil.NoSuchProcess:
                pass
        self.release_reservation()
        self.save(state='STOPPED', stop_reason='signal (kill -TERM of the driver)', stopped_utc=utc())
        raise SystemExit(143)

    def dry_run(self):
        """Plan and every pre-stage check on the real output, without running a stage or waiting for FAST_READY.json."""
        report = dict(runner_check=self.check_runner())
        commands, plan_cmd = self.plan()
        report['plan'] = {k: ' '.join(v) for k, v in commands.items()}
        flags = dict(merged_verified=self.merged_verified(), grid_verified=self.grid_verified())
        report['flags'] = flags
        report['other_runner_processes'] = self.other_runner_processes()
        report['stages'] = {}
        for stage in STAGES:
            r = report['stages'][stage] = {}
            if flags['merged_verified'] and stage in ('catalogue', 'extract', 'merge') or \
                    flags['grid_verified'] and stage in ('grid', 'grid_merge'):
                r['would'] = 'skip (run_campaign verified rule)'
                continue
            try:
                self.admission_checks(stage)
                r['admission'] = 'ok'
            except Stop as exc:
                r['admission'] = f'would stop: {exc}'
            except Exception as exc:          # noqa: BLE001
                r['admission'] = f'not evaluable yet: {exc!r}'
            if stage in FAST_TOOL:
                flag = self.fast_dir/'FAST_READY.json'
                if not flag.exists():
                    r['fast'] = f'FAST_READY.json absent: would poll every {self.a.fast_poll_s} s up to {self.a.fast_wait_s} s'
                else:
                    a_wait, self.a.fast_wait_s = self.a.fast_wait_s, 0
                    info, why = self.fast_choice(stage)
                    self.a.fast_wait_s = a_wait
                    r['fast'] = why
                    if info:
                        r['procs_now'] = self.choose_procs(FAST_TOOL[stage], info['flag'])
                        self.release_reservation()
            r['would'] = 'run ' + ' '.join(commands[stage])
        print(json.dumps(report, indent=1, default=str))
        return report

    def main(self):
        if self.a.dry_run:
            return self.dry_run()
        signal.signal(signal.SIGTERM, self.stop_children)
        signal.signal(signal.SIGINT, self.stop_children)
        if self.pid_path.exists():
            old = self.pid_path.read_text().strip()
            if old.isdigit() and Path(f'/proc/{old}').exists() and 'lane_driver.py' in Path(f'/proc/{old}/cmdline').read_bytes().decode(errors='replace'):
                raise SystemExit(f'another lane driver for snapshot {self.snap} is alive (pid {old})')
        others = self.other_runner_processes()
        if others:
            raise SystemExit(f'processes of ours already work on snapshot {self.snap}: {others}')
        self.pid_path.write_text(f'{os.getpid()}\n')
        self.save(state='STARTING')
        self.log(f'driver start pid {os.getpid()} host {socket.gethostname()} nice {os.getpriority(os.PRIO_PROCESS, 0)}')
        try:
            self.status['runner_check'] = self.check_runner()
            commands, plan_cmd = self.plan()
            self.save(plan_command=plan_cmd, plan={k: ' '.join(v) for k, v in commands.items()})
            self.log(f'runner check {self.status["runner_check"]}; plan has {len(commands)} stages')
            flags = dict(merged_verified=self.merged_verified(), grid_verified=self.grid_verified())
            self.save(start_flags=flags)
            self.log(f'start flags {flags}')
            for stage in STAGES:
                self.save(current_stage=stage, state='RUNNING')
                self.stage(stage, commands[stage], flags)
            self.save(state='DONE', current_stage=None, finished_utc=utc())
            self.log('all stages done')
        except Stop as exc:
            self.save(state='STOPPED', stop_reason=str(exc), stopped_utc=utc())
            self.log(f'STOPPED: {exc}')
            raise SystemExit(2)
        except Exception as exc:              # noqa: BLE001
            import traceback
            self.save(state='STOPPED', stop_reason=f'driver error: {exc!r}', traceback=traceback.format_exc()[-3000:], stopped_utc=utc())
            self.log(f'STOPPED (driver error): {exc!r}')
            raise SystemExit(3)
        finally:
            try:
                if self.pid_path.read_text().strip() == str(os.getpid()):
                    self.pid_path.unlink()
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runner', type=Path, required=True, help='deployed runner directory (R/code/fullsnap_production_v2)')
    ap.add_argument('--config', type=Path, help='default RUNNER/config.json')
    ap.add_argument('--snap', type=int, required=True)
    ap.add_argument('--python', default=sys.executable)
    ap.add_argument('--receipt', default='runner_s5_schema5_20261126T061928Z.sha256')
    ap.add_argument('--fast-dir', type=Path,
                    default=Path('/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2'))
    ap.add_argument('--rss-stop-gib', type=float, default=16.)
    ap.add_argument('--fast-rss-cap-gib', type=float, default=32.)
    ap.add_argument('--max-fast-procs', type=int, default=4)
    ap.add_argument('--fast-wait-s', type=int, default=7200)
    ap.add_argument('--fast-poll-s', type=int, default=600)
    ap.add_argument('--admission-wait-s', type=int, default=86400)
    ap.add_argument('--retry-wait-s', type=int, default=900)
    ap.add_argument('--max-retries', type=int, default=3)
    ap.add_argument('--dry-run', action='store_true', help='plan + pre-stage checks only; runs no stage')
    # VR1: machine-derived admission and booking budgets
    ap.add_argument('--floor-gib', type=float, help='memory floor (default guarded_run rule: max(5, 0.12 x MemTotal) GiB)')
    ap.add_argument('--load-max', type=float, help='1-min load limit (default guarded_run rule: 0.75 x cpus)')
    ap.add_argument('--budget-gib', type=float, help='RSS budget of all our processes (default 112, AK/AH)')
    ap.add_argument('--max-busy-procs', type=int, help='booking cap on busy processes of ours (default none)')
    a = ap.parse_args()
    global FLOOR_GiB, LOAD_MAX, BUDGET_GiB, MAX_BUSY
    import psutil
    FLOOR_GiB = a.floor_gib if a.floor_gib is not None else max(5.0, .12*psutil.virtual_memory().total/2**30)
    LOAD_MAX = a.load_max if a.load_max is not None else .75*os.cpu_count()
    BUDGET_GiB = a.budget_gib if a.budget_gib is not None else BUDGET_GiB
    MAX_BUSY = a.max_busy_procs
    if os.getpriority(os.PRIO_PROCESS, 0) < 19:
        raise SystemExit('start the lane driver with nice -n 19')
    Driver(a).main()


if __name__ == '__main__':
    main()
