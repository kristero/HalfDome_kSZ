"""VR1 gate cleanup (leukermeer, production venv): delete files WE created during the gates that hold raw COSMA bytes or
local decodes (chunk-0 stub copies, COSMA top copies, diagnostic arrays), one receipt per file in vr1_gate/cleanup/.
Refuses anything outside /data1/nagainis_vr1/ and /data2/nagainis/HalfDome_runtime/vr1_gate/, symlinks (hypernova links
are never touched) and files not owned by us. Empty folders under /data1/nagainis_vr1 are removed afterwards.

    python gate_cleanup.py PATH [PATH ...]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ALLOWED = ('/data1/nagainis_vr1/', '/data2/nagainis/HalfDome_runtime/vr1_gate/')
OUT = Path('/data2/nagainis/HalfDome_runtime/vr1_gate/cleanup')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rc = 0
    for arg in sys.argv[1:]:
        p = Path(arg)
        rec = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), path=str(p))
        if not str(p).startswith(ALLOWED) or p.is_symlink() or not p.is_file() or p.stat().st_uid != os.getuid():
            rec.update(refused=True, reason='outside the gate folders, a symlink, not a file or not ours')
            rc = 3
        else:
            rec.update(bytes=p.stat().st_size, sha256_before_delete=sha(p),
                       reason='VR1 gate: own copy of COSMA bytes / local decode, not needed after the gates')
            p.unlink()
            rec['gone'] = not p.exists()
            rc = rc or (0 if rec['gone'] else 3)
        name = str(p).strip('/').replace('/', '__')
        (OUT/f'{name}.json').write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec))
    for d in sorted(Path('/data1/nagainis_vr1').rglob('*'), key=lambda x: -len(str(x))):
        if d.is_dir() and not d.is_symlink() and not any(d.iterdir()):
            d.rmdir()
    return rc


if __name__ == '__main__':
    sys.exit(main())
