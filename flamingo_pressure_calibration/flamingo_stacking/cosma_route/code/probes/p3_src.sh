#!/bin/bash
P=/net/schelde/data2/nagainis/HalfDome_runtime/AW_cosma_probe_20261101/venv
D=$(ls -d $P/lib/python3*/site-packages/hdfstream)
sed -n 1,231p $D/decoding.py
sed -n 1,120p $D/streaming_decoder.py
grep -n 'class NormalizedSlice' -A60 $D/slice_utils.py | head -90
