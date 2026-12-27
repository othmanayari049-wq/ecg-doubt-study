# Can AI settle a cardiologist's doubt about a heart attack on an ECG?
Protocol fixed 26 Dec 2026, before any model was trained or any ECG signal was opened.

**Data.** PTB-XL 1.0.3 (21,799 ECGs, 18,869 patients, 1984-2001, CC BY 4.0). Signals from a mirror on Hugging Face, checked against the official checksums on a sample.

**Labels.** Infarct codes only (IMI, ASMI, ILMI, AMI, ALMI, LMI, IPLMI, IPMI, PMI); the "injury" codes (INJ*) are not counted as infarct.
- Certain infarct: highest infarct likelihood = 100. Certain no infarct: no infarct code and no injury code. Doubtful: highest infarct likelihood above 0 and below 100.
- Settled group: patients with a doubtful ECG and at least one certain ECG. Index = the first doubtful ECG. "Confirmed" if any other ECG of the patient is certain infarct, otherwise "not confirmed".

**Already known when this was written (labels only, no signals):** 414 settled patients, 167 confirmed and 247 not. Confirmed share by wording: 15 % likelihood 69/228, 35 % 7/22, 50 % 77/142, 80 % 14/22. So the doctor's wording alone carries information and is the baseline to beat.

**Model.** 1D residual network, 12 leads, 100 Hz, 10 s. Trained only on certain ECGs of patients outside the settled group (folds 1-8; fold 9 picks the epoch; fold 10 tests ordinary performance). Five seeds, scores averaged. The settled group is scored once, after training is finished.

**Baselines on the settled group** (logistic regression, 5-fold, 20 repeats): (a) wording; (b) wording + age + sex + device + site + human-validated; (c) = (b) + network score.

**Primary test.** AUC of the network on the settled group, 95 % interval from 2,000 patient resamples.
**Key secondary test.** AUC gain of (c) over (b), same resamples.

| Outcome | Conclusion |
|---|---|
| Network lower bound > 0.5 and gain lower bound > 0 | AI adds information the doctor and the record do not already give |
| Network lower bound > 0.5, gain not above 0 | AI only repeats what wording and record details already say |
| Network lower bound <= 0.5 | The idea fails |

**Checks for shortcuts and weak spots:** AUC inside each wording level (15, 50), inside each device family, for settling ECG within 7 days / later, without patients that have both certain infarct and certain no-infarct ECGs, and with settling ECG on a different device.

**Limits known in advance.** The settling ECG is another cardiologist reading, not a scan or a blood test. The same cardiologist may have read both. A new infarct can happen between two ECGs. Patients with several ECGs are not typical patients.

All results are reported whatever the outcome.

**Correction, 26 Dec 2026, after the study.** PTB-XL was recorded 1989-1996. The years 1984-2001 above come from its date column, which is shifted at random per patient; the time between two ECGs of one patient is kept.
