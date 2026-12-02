#!/bin/bash
# VR1 deploy (laptop orchestrates only): route code + plans -> leukermeer RT/code, and (with --runner) the runner
# fullsnap_production_v2 (every file of receipts/runner_vr1_fgas8_20261202T173718Z.sha256 + that receipt + the legacy
# receipt) and the three legacy modules (../fullsnap_calibration) -> OUT/code. Manifests are made here and checked there
# (sha256sum -c); receipts in VR1/receipts. VR1 generalisation of the ST1 st1_deploy.sh (host leukermeer, two targets).
#   bash st1_deploy.sh [--runner]
set -e
V=/home/cbllover/HalfDome/flamingo_pressure_calibration/overlap_covariance_L1_m9_0077_20261012/BB_shell_base_preflight_20261109/tests/VR1_fgas8_leukermeer_route
C=$V/code
RUNNER_LOCAL=/home/cbllover/HalfDome/flamingo_pressure_calibration/fullsnap_production_v2
RECEIPT=runner_vr1_fgas8_20261202T173718Z.sha256
RT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8_route
OUT=/data2/nagainis/HalfDome_runtime/fullsnap_v2_fgas8
HOST=strw-leukermeer
SSH=/mnt/c/Windows/System32/OpenSSH/ssh.exe; SCP=/mnt/c/Windows/System32/OpenSSH/scp.exe
SCR=${TMPDIR:-/tmp}/vr1_deploy_$$
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
rm -rf $SCR && mkdir -p $SCR
FILES="s1_common.py s1_cosma.py s1_local.py s1_supervisor.py s1_task.py s1_status.sh lane_driver.py st1_tail.sh st1_status_writer.py st1_preconditions.py vr1_fgas8_production.json vr1_gateA.json vr1_gateB.json vr1_runpy.sh vr1_launch.sh"
(cd $C && sha256sum $FILES > $SCR/MANIFEST && tar czf $SCR/route.tgz $FILES)
timeout 300 $SCP -q $SCR/route.tgz $HOST:/tmp/vr1_code_$$.tgz
timeout 300 $SCP -q $SCR/MANIFEST $HOST:/tmp/vr1_code_$$.sha256
if [ "$1" = "--runner" ]; then
  (cd $RUNNER_LOCAL && awk '{print $2}' receipts/$RECEIPT > $SCR/runner_files.txt \
     && tar czf $SCR/runner.tgz -T $SCR/runner_files.txt receipts/$RECEIPT receipts/legacy_imported_readonly_20261118.sha256)
  (cd $RUNNER_LOCAL/../fullsnap_calibration && tar czf $SCR/legacy.tgz common.py flamingo_io.py catalogue_stage.py)
  timeout 600 $SCP -q $SCR/runner.tgz $HOST:/tmp/vr1_runner_$$.tgz
  timeout 300 $SCP -q $SCR/legacy.tgz $HOST:/tmp/vr1_legacy_$$.tgz
fi
timeout 300 $SSH $HOST 'bash -s' <<REMOTE
set -e
umask 077
mkdir -p $RT/code $RT/deploy_receipts && cd $RT/code
for L in /tmp/nagainis_vr1_fgas8_locks/supervisor.lock /tmp/nagainis_vr1_gateA_locks/supervisor.lock /tmp/nagainis_vr1_gateB_locks/supervisor.lock; do
  if [ -e \$L ] && ! flock -n \$L true; then echo "a supervisor holds \$L: stop it first"; exit 3; fi
done
tar xzf /tmp/vr1_code_$$.tgz && rm -f /tmp/vr1_code_$$.tgz
mv /tmp/vr1_code_$$.sha256 $RT/deploy_receipts/code_deploy_$STAMP.sha256
echo "route code OK files: \$(sha256sum -c $RT/deploy_receipts/code_deploy_$STAMP.sha256 | tee $RT/deploy_receipts/code_deploy_${STAMP}_check.txt | grep -c ': OK$')"
if [ -e /tmp/vr1_runner_$$.tgz ]; then
  R=$OUT/code/fullsnap_production_v2; G=$OUT/code/fullsnap_calibration
  if [ -e \$R ] || [ -e \$G ]; then echo "runner already deployed at \$R (not overwritten)"; rm -f /tmp/vr1_runner_$$.tgz /tmp/vr1_legacy_$$.tgz; exit 4; fi
  mkdir -p \$R \$G
  tar xzf /tmp/vr1_runner_$$.tgz -C \$R && tar xzf /tmp/vr1_legacy_$$.tgz -C \$G && rm -f /tmp/vr1_runner_$$.tgz /tmp/vr1_legacy_$$.tgz
  (cd \$R && sha256sum -c receipts/$RECEIPT > $RT/deploy_receipts/runner_check_$STAMP.txt; echo "runner OK files: \$(grep -c ': OK$' $RT/deploy_receipts/runner_check_$STAMP.txt) of \$(wc -l < receipts/$RECEIPT); receipt sha256 \$(sha256sum receipts/$RECEIPT | cut -c1-16); files on disk \$(find . -maxdepth 1 -type f | wc -l)")
  (cd \$G && sha256sum -c \$R/receipts/legacy_imported_readonly_20261118.sha256 > $RT/deploy_receipts/legacy_check_$STAMP.txt; echo "legacy OK files: \$(grep -c ': OK$' $RT/deploy_receipts/legacy_check_$STAMP.txt)")
fi
REMOTE
mkdir -p $V/receipts
cp $SCR/MANIFEST $V/receipts/route_code_deploy_$STAMP.sha256
[ "$1" = "--runner" ] && cp $SCR/runner_files.txt $V/receipts/runner_deploy_files_$STAMP.txt
echo "deploy stamp $STAMP"
rm -rf $SCR
