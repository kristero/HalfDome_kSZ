#!/bin/bash
# VR1 gate launcher (run on leukermeer through `ssh.exe strw-leukermeer 'bash -s' < gate_launch.sh` with GATE=A|B set in
# the first line, or as `bash gate_launch.sh A|B`). Records load, memory and `ps -u nagainis` before the launch, refuses
# when any campaign process of ours runs or load1 >= 32, then starts the gate supervisor detached at nice 19
# (--files 17 --no-tail; tasks run under their own flocks; booking cap max_busy_procs = 4 in the gate plans).
GATE=${1:-$GATE}; EXTRA="${@:2}"
RT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route
G=/data2/nagainis/HalfDome_runtime/vr1_gate
PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python
PLAN=$RT/code/vr1_gate$GATE.json
mkdir -p $G/$GATE/logs
REC=$G/$GATE/logs/launch_$(date -u +%Y%m%dT%H%M%SZ).txt
{ date -u; uptime; free -g | sed -n 1,2p; df -h /data1 /data2 /tmp | tail -n +2; echo "ps -u nagainis:"; ps -u nagainis -o pid,etime,pcpu,rss,args | grep -v "sshd\|ps -u\|grep\|bash -s\|systemd\|sd-pam" | cut -c1-200; } > $REC
L1=$(cut -d' ' -f1 /proc/loadavg)
if ps -u nagainis -o args | grep -q "[s]1_supervisor.py\|[p]ipeline.py\|[g]as_grid.py\|[s]1_cosma.py\|[l]ane_driver.py"; then echo "refused: campaign process running" | tee -a $REC; exit 3; fi
if awk "BEGIN{exit !($L1 >= 32)}"; then echo "refused: load $L1" | tee -a $REC; exit 3; fi
cd $RT/code
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONDONTWRITEBYTECODE=1
setsid nohup nice -n 19 $PY -B s1_supervisor.py --plan $PLAN --files 17 --no-tail --tick 20 $EXTRA > $G/$GATE/logs/supervisor.out 2>&1 < /dev/null &
echo $! > $G/$GATE/logs/supervisor.pid
echo "launched gate $GATE supervisor pid $(cat $G/$GATE/logs/supervisor.pid) $(date -u +%FT%TZ)" | tee -a $REC
cat $REC
