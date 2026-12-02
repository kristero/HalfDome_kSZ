#!/bin/bash
# ST1 (2026-11-29): tail of one stage-1 output = the stage-0 lane driver (hash-equal copy next to this file) run with the
# stage-1 config. Started by s1_supervisor.py through s1_task.py (nice 19, own flock, receipt state/tasks/SSSS_tail.json).
# VR1 (2026-12-02): the lane driver is the generalised FT2 copy next to this file; five more positional arguments pass the
# machine-derived admission (guarded_run rule) and the booking budgets of the plan.
#   bash st1_tail.sh SNAP RUNNER_DIR CONFIG RUNNER_RECEIPT FAST_DIR PYTHON FLOOR_GIB LOAD_MAX BUDGET_GIB MAX_BUSY MAX_FAST_PROCS
# Positional arguments on purpose: the s1_task command line then never holds the pair ('--snap', SNAP), which
# lane_driver.other_runner_processes would read as a second tree on this snapshot. exec: the driver keeps this PID.
set -e
SNAP=${1:?snap}; RUNNER=${2:?runner}; CONFIG=${3:?config}; RECEIPT=${4:?receipt}; FAST=${5:?fast_dir}; PY=${6:?python}
FLOOR=${7:?floor_gib}; LOADMAX=${8:?load_max}; BUDGET=${9:?budget_gib}; MAXBUSY=${10:?max_busy}; MAXFAST=${11:?max_fast_procs}
HERE=$(cd "$(dirname "$0")" && pwd)
echo "st1_tail.sh $(date -u +%FT%TZ) snap $SNAP nice $(nice) host $(hostname -s) floor $FLOOR load_max $LOADMAX budget $BUDGET max_busy $MAXBUSY max_fast $MAXFAST"
exec "$PY" -B "$HERE/lane_driver.py" --runner "$RUNNER" --config "$CONFIG" --snap "$SNAP" --receipt "$RECEIPT" \
    --fast-dir "$FAST" --floor-gib "$FLOOR" --load-max "$LOADMAX" --budget-gib "$BUDGET" --max-busy-procs "$MAXBUSY" \
    --max-fast-procs "$MAXFAST"
