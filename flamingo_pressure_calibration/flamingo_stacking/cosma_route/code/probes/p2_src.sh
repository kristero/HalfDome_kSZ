#!/bin/bash
P=/net/schelde/data2/nagainis/HalfDome_runtime/AW_cosma_probe_20261101/venv
D=$(ls -d $P/lib/python3*/site-packages/hdfstream)
ls $D; wc -l $D/*.py
sed -n 1,400p $D/connection.py
grep -n 'def \|slice\|request_slices\|Accept\|encoding\|gzip' $D/remote_dataset.py | head -60
