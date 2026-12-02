#!/bin/bash
# VR1: fetch the small gate receipts/JSON from leukermeer into VR1/out/fetched (laptop orchestrates; no data files:
# *.hdf5/*.npz/*.npy are excluded). Run: bash fetch.sh
set -e
V=/home/cbllover/HalfDome/flamingo_pressure_calibration/overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/VR1_fgas8_leukermeer_route
F=$V/out/fetched
SSH=/mnt/c/Windows/System32/OpenSSH/ssh.exe; SCP=/mnt/c/Windows/System32/OpenSSH/scp.exe
T=/tmp/vr1_fetch_$$.tgz
timeout 300 $SSH strw-leukermeer 'bash -s' <<REMOTE
set -e
G=/data2/nagainis/HalfDome_runtime/vr1_gate
RT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route
WV=/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/tests/VR1_fgas8_leukermeer_route
S=/tmp/vr1_fetch_stage_$$; rm -rf \$S; mkdir -p \$S/ledgers \$S/deploy_receipts
for g in A B; do
  mkdir -p \$S/gate_\$g \$S/\${g}_out_0077
  (cd \$G/\$g && find receipts state logs -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.out' -o -name '*.log' \) | tar cf - -T - ) | tar xf - -C \$S/gate_\$g
  (cd \$G/\${g}_out/0077 && find . -maxdepth 2 -type f -name '*.json' | tar cf - -T - ) | tar xf - -C \$S/\${g}_out_0077
done
for d in g2 g3 verify cleanup; do [ -d \$G/\$d ] && mkdir -p \$S/\$d && cp \$G/\$d/*.json \$S/\$d/ 2>/dev/null || true; done
cp \$WV/probe_ledger.jsonl \$G/ledger_gate_preconditions.jsonl \$RT/deploy_receipts/cosma_ledger_preconditions.jsonl \$S/ledgers/
cp \$RT/deploy_receipts/*.txt \$RT/deploy_receipts/*.json \$RT/deploy_receipts/*.sha256 \$S/deploy_receipts/ 2>/dev/null || true
cp \$G/preconditions_gate*.json \$S/deploy_receipts/ 2>/dev/null || true
tar czf $T -C \$S . && rm -rf \$S
du -b $T | cut -f1
REMOTE
mkdir -p $F
timeout 300 $SCP -q strw-leukermeer:$T $F/fetch.tgz
timeout 60 $SSH strw-leukermeer "rm -f $T"
tar xzf $F/fetch.tgz -C $F && rm -f $F/fetch.tgz
find $F -type f | wc -l
