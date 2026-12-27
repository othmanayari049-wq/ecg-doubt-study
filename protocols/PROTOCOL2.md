# Protocol 2: outside tests of "can AI settle the doubt about a heart attack on an ECG?"
Fixed 26 Dec 2026, after the PTB-XL result (AUC 0.782), before any signal of MIMIC-IV-ECG or PTB was scored and before any new model was trained. Only report texts, labels and counts had been read.

## A. Another hospital and country (confirmatory)
MIMIC-IV-ECG 1.0 (800,035 ECGs, 161,352 patients, Boston; machine reports). `mimic_cohort.py` sorts report lines into certain infarct, doubtful infarct ("possible", "probable", "cannot rule out", "consider", "may be") and none; acute alerts and injury lines are neither. ECGs flagged for pacing, lead or quality problems are dropped.
- Index = first doubtful ECG of a patient. Settled patients: 28,970. Test sample: 4,000 of them at random (seed 0).
- Reference 1 (primary) = nearest certain ECG in time. Reference 2 = consensus: 3 or more certain ECGs that agree in at least 80 %.
- A1: the five PTB-XL networks, unchanged. A2: three networks of the same design trained on certain MIMIC ECGs of patients outside the settled group (one ECG per patient, 6,000 infarct and 14,000 none, 10 % for picking the epoch).
- Baseline: gradient boosting and logistic regression on wording, location named, heart rate, intervals and axes from the machine. 5-fold inside the test sample, AUC inside folds.
- **Pass:** A1 lower 95 % bound > 0.5; and A2 + baseline beats the baseline with a lower bound > 0. Predicted A1: 0.65 to 0.75.
- Weakness known now: both the doubt and the answer come from a machine rule, so this tests transfer and repeatability, not medical truth.

## B. Heart attacks diagnosed in hospital
PTB database (516 recordings in the Challenge 2021 copy; diagnoses from the clinical record). Unchanged PTB-XL networks, first 10 s. (1) infarct against healthy controls; (2) infarct against other heart disease. Patient numbers are missing in this copy, so neighbouring recordings with the same age and sex are treated as one patient in the intervals.
- **Pass:** AUC against healthy controls with lower bound > 0.8. Prediction for (2): clearly lower.

## C. Doctor-read labels only
Same design, five networks, trained only on ECGs validated by a human and not started from a machine report. Test: the 212 patients with both ECGs read by a doctor. **Pass:** gain over wording has lower bound > 0.

## D. Other findings
One network with three outputs (infarct, hypertrophy class, ST-T class), certain labels only, all patients settled for any class held out, five seeds. Same settled design. Hypertrophy 197 patients, ST-T 121. Conduction has 22 and is not tested. **Pass:** lower bound > 0.5, per finding.

## E. A large pretrained model
ECGFounder (over 10 million ECGs, not trained on PTB-XL): (1) no training: highest of its infarct outputs; (2) frozen features with logistic regression trained on the same certain PTB-XL ECGs. Test: the 414 patients. No prediction which is better.

## F. Use at a fixed threshold
Two thresholds from fold 9 (certain ECGs): 95 % sensitivity and 95 % specificity. Reported on the 414: how many doubts fall below, between and above, and how often each group was confirmed.

## G. Descriptive only
Different reader for the two ECGs (15 patients); agreement of two certain readings of the same patient (93.4 % of 1,672 patients, already known); hiding lead groups.

The 414 patients were already used once. C, E and F look at them again and are supporting, not independent, evidence. A, B and D are new data or new labels. Everything is reported.
