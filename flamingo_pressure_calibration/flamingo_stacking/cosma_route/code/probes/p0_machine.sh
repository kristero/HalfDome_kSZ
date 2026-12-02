#!/bin/bash
# VR1 probe 0 (read-only except creating our own empty folders): machine state, our processes, disks, hypernova layout.
set -u
WV=/net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/tests/VR1_fgas8_leukermeer_route
echo "== host $(hostname) $(date -u +%FT%TZ)"; uptime; nproc; free -g | head -2
grep -E 'MemTotal|MemAvailable' /proc/meminfo
echo "== our processes"; ps -u nagainis -o pid,ppid,ni,pcpu,rss,etime,args --sort=-pcpu | head -20
echo "== other users top cpu"; ps -eo user,pcpu,rss,args --sort=-pcpu | head -8
echo "== disks"; df -h /data2 /data1 /tmp /net/schelde/data2 2>&1
ls -ld /data2 /data1 /tmp; ls -la /data2 | head -30; ls -la /data1 | head -30
echo "== create own folders"
mkdir -p /data2/nagainis && ls -ld /data2/nagainis
mkdir -p /data1/nagainis_vr1 && ls -ld /data1/nagainis_vr1
mkdir -p $WV && ls -ld $WV
stat -f -c 'fs %T' /data2 /data1 /tmp
echo "== hypernova HYDRO_STRONGEST_AGN"
H=/net/hypernova/data2/FLAMINGO/L1000N1800/HYDRO_STRONGEST_AGN
ls -la $H; ls -la $H/snapshots | head; ls -la $H/snapshots/flamingo_0077 | head; ls $H/snapshots/flamingo_0077/* | head -5
ls -la $H/SOAP-HBT 2>&1 | head -30
echo "== hypernova HYDRO_FIDUCIAL layout for comparison"
F=/net/hypernova/data2/FLAMINGO/L1000N1800/HYDRO_FIDUCIAL
ls -la $F/snapshots/flamingo_0077 | head; ls $F/SOAP-HBT | head -5; ls $F/SOAP-HBT/membership_0077 | head -3
echo "== venvs"
/home/nagainis/HalfDome/flamingo_pressure_calibration/profile_test_L1_m9_0077_20261007/venv/bin/python -c 'import numpy,h5py,scipy,psutil,sys;print(sys.version.split()[0],numpy.__version__,h5py.__version__,h5py.version.hdf5_version,scipy.__version__,psutil.__version__)'
/net/schelde/data2/nagainis/HalfDome_runtime/AW_cosma_probe_20261101/venv/bin/python -c 'import hdfstream,h5py,numpy,requests,sys;print(sys.version.split()[0],hdfstream.__version__ if hasattr(hdfstream,"__version__") else "?",h5py.__version__,numpy.__version__,requests.__version__)'
echo "== W fast_tools_v2"; ls -la /net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2 | head -30
cat /net/schelde/data2/nagainis/HalfDome_runtime/BB_shell_base_preflight_20261109/fast_tools_v2/FAST_READY.json
echo "== /tmp our dirs"; ls -ld /tmp/nagainis* 2>&1
