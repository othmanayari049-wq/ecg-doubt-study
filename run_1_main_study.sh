#!/bin/bash
set -e
mkdir -p data sig results
B=https://huggingface.co/datasets/roisincrtai/ptb-xl-1.0.3/resolve/main
for f in ptbxl_database.csv scp_statements.csv SHA256SUMS.txt; do curl -fL -o data/$f $B/$f; done
for i in 0 1 2 3 4; do curl -fL -o sig/train-0000$i-of-00005.parquet https://huggingface.co/datasets/dronefreak/PhysioNet-Challenge-2021/resolve/main/data/ptb-xl/train-0000$i-of-00005.parquet; done
python3 code/build.py; python3 code/verify.py
for s in 0 1 2 3 4; do python3 code/train.py $s 12; done
python3 code/evaluate.py; python3 code/corrected.py; python3 code/report_baseline.py; python3 code/recheck.py
