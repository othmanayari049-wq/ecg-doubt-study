#!/bin/bash
# after run_1_main_study.sh
set -e
mkdir -p mimic sig
H=https://huggingface.co
curl -fL -o sig/ptb.parquet $H/datasets/dronefreak/PhysioNet-Challenge-2021/resolve/main/data/ptb/train-00000-of-00001.parquet
curl -fL -o sig/ecgfounder.pth $H/PKUDigitalHealth/ECGFounder/resolve/main/12_lead_ECGFounder.pth
[ -d ECGFounder ] || git clone --depth 1 https://github.com/PKUDigitalHealth/ECGFounder.git
export ECGFOUNDER=$PWD/ECGFounder
python3 code/mimic_tables.py; python3 code/mimic_cohort.py; python3 code/mimic_get.py
python3 code/testB.py; python3 code/testA1.py; python3 code/founder.py run
for s in 0 1 2 3 4; do python3 code/train2.py doctor $s; done
for s in 0 1 2; do python3 code/train2.py mimic $s; done
for s in 0 1 2 3 4; do python3 code/train2.py multi $s; done
for p in C D E F A2; do python3 code/analyse2.py $p; done
python3 code/lead_hiding.py; python3 code/recheck2.py; python3 code/figure2.py
python3 code/paper_extra.py; python3 code/ordinary.py; python3 code/subgroups.py; python3 code/sex_check.py
python3 code/figdata.py; python3 code/beats.py; bash run_curves.sh
cd paper; python3 make_numbers.py; python3 make_figures.py
