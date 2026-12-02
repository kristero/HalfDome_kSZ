#!/bin/bash
# runpy.sh VENV(probe|prod) SCRIPT [args...]: run a python script at nice 19 with 1 numerical thread (tcsh login shell -> bash).
case "$1" in probe) PY=/net/schelde/data2/nagainis/HalfDome_runtime/AW_cosma_probe_20261101/venv/bin/python;;
  prod) PY=/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python;; *) echo bad venv; exit 9;; esac
shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HDF5_USE_FILE_LOCKING=FALSE PYTHONDONTWRITEBYTECODE=1
exec nice -n 19 "$PY" -B "$@"
