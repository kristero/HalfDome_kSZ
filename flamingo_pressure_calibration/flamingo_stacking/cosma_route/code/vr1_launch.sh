#!/bin/bash
# VR1 production launch / restart on leukermeer (NOT RUN by VR1: the user books leukermeer, 16 cores / ~160 GB, in the
# group sheet and gives the go). Usage on leukermeer (tcsh login shell -> bash):
#   bash /data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route/code/vr1_launch.sh --maas-clear=<UTC> [--resume] [--retry-failed]
# 1. refuses without --maas-clear=<UTC> (maas must run no COSMA stream: the 4-stream cap is per host; VR1c g) or if a
#    supervisor of this plan holds its lock;
# 2. records load, memory, disks and `ps -u nagainis` (logs/launch_<UTC>.txt);
# 3. runs st1_preconditions.py (all checks must pass; --resume skips the fresh-state check);
# 4. starts the supervisor and the status writer detached at nice 19 (PIDs in logs/).
set -e
RT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route
PLAN=$RT/code/vr1_fgas8_production.json
PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python
RESUME=""; RETRY=""
MAAS_CLEAR=""
for a in "$@"; do case "$a" in --resume) RESUME=--resume;; --retry-failed) RETRY=--retry-failed;; --maas-clear=*) MAAS_CLEAR=${a#--maas-clear=};; *) echo "unknown $a"; exit 2;; esac; done
# VR1c (g): leukermeer has no ssh key for maas, so the maas check is made from the laptop just before the launch:
#   ssh.exe strw-maas "pgrep -c -u nagainis -f '[h]dfstream|[s]1_cosma|[h]c_fetch'"     (must print 0)
# and confirmed here with --maas-clear=<UTC of that check>, which is written into the launch record.
if [ -z "$MAAS_CLEAR" ]; then echo 'give --maas-clear=<UTC> after checking that maas runs no COSMA stream: not launched'; exit 5; fi
L=/tmp/nagainis_vr1_fgas8_locks/supervisor.lock
if [ -e $L ] && ! flock -n $L true; then echo "a supervisor holds $L"; exit 3; fi
mkdir -p $RT/logs
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
{ date -u; echo "maas COSMA check (laptop, --maas-clear): $MAAS_CLEAR"; uptime; free -g | sed -n 1,2p; df -h /data1 /data2 /tmp | tail -n +2; echo "ps -u nagainis:"; ps -u nagainis -o pid,etime,pcpu,rss,args | cut -c1-200; } > $RT/logs/launch_$STAMP.txt
cd $RT/code
bash vr1_runpy.sh prod st1_preconditions.py --plan $PLAN $RESUME --out $RT/deploy_receipts/preconditions_launch_$STAMP.json | tee -a $RT/logs/launch_$STAMP.txt
grep -q '"all_passed": true' $RT/deploy_receipts/preconditions_launch_$STAMP.json || { echo "preconditions failed: not launched"; exit 4; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONDONTWRITEBYTECODE=1
setsid nohup nice -n 19 $PY -B s1_supervisor.py --plan $PLAN --tick 30 $RETRY >> $RT/logs/supervisor.out 2>&1 < /dev/null &
echo $! > $RT/logs/supervisor.pid
if ! pgrep -u nagainis -f "[s]t1_status_writer.py --plan $PLAN" > /dev/null; then
  setsid nohup nice -n 19 $PY -B st1_status_writer.py --plan $PLAN --interval 600 >> $RT/logs/st1_status_writer.out 2>&1 < /dev/null &
  echo $! > $RT/logs/status_writer.pid
fi
echo "launched supervisor $(cat $RT/logs/supervisor.pid) at $STAMP" | tee -a $RT/logs/launch_$STAMP.txt
