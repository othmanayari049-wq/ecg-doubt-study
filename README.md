<h1 align="center">When the ECG report says “possible infarct”</h1>
<p align="center"><b>Can a neural network settle the doubt?</b><br>Code, protocols, results and 18 trained networks</p>
<p align="center">
<a href="https://doi.org/10.5281/zenodo.25690723"><img alt="DOI: 10.5281/zenodo.25690723" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25690723.svg"></a>
<a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/code-MIT-174f9e"></a>
<img alt="Python 3.13" src="https://img.shields.io/badge/python-3.13-174f9e">
<img alt="PyTorch 2.16" src="https://img.shields.io/badge/pytorch-2.16-174f9e">
<img alt="No GPU needed" src="https://img.shields.io/badge/GPU-not%20needed-174f9e">
<img alt="Research only" src="https://img.shields.io/badge/use-research%20only-d9652b">
</p>

An ECG report often names a heart attack scar (an *infarct*) only as “possible”. Little is known about how neural networks do on such an ECG, because the report gives no answer to test against.

Many patients have a second ECG that was read **with certainty**. This study uses that reading as the answer. The networks learn only from clear ECGs of *other* patients, then score the doubtful one.

> [!WARNING]
> For research only. This is not a medical device. The study is not peer reviewed and no physician has reviewed it yet. The answer used here is another ECG reading, not proof of a heart attack.

![Main results: the networks beat the best report or machine baseline in six tests, and the share of doubts settled as infarct rises with the score](paper/figures/main_results.png)

## Main findings

1. **Doubtful ECGs hold more information than the report passes on.** On 414 patients the network reached an AUC of 0.78, against 0.63 for the whole coded report.
2. **A network trained in one hospital loses strength in another.** Moved unchanged from Germany to Boston it reached 0.71, no better than the machine's own record (0.70). Trained there, it reached 0.80.
3. **Results on clear ECGs are too optimistic.** The same network scores 0.98 on clear ECGs. A cut-off with 94 % specificity on clear ECGs had only 66 % on doubtful ones.
4. **It may be weaker in women.** AUC 0.70 in women and 0.83 in men. This test was not planned, and other models showed smaller, uncertain differences.

## Try it in one minute

No data download and no GPU needed.

```sh
git clone https://github.com/othmanayari049-wq/ecg-doubt-study.git
cd ecg-doubt-study
pip install -r requirements.txt
python code/demo.py
```

```text
ECG             score   position                        read with certainty on another ECG
PTB-XL 7028     +5.27   above the high cut-off          infarct
PTB-XL 5628     -3.76   between the cut-offs            no infarct
PTB-XL 4058     +1.22   above the high cut-off          no infarct (the network is wrong here)
```

These are the three patients below. The third is an error, shown on purpose. We picked them as examples; they are not a random sample.

![Three patients: doubtful ECG on top, the certain ECG of the same patient below](paper/figures/examples.png)

To score your own recording, run `python code/demo.py my_ecg.npy`. The file must hold 12 × 1000 values: millivolts, 100 Hz, 10 seconds, leads I, II, III, aVR, aVL, aVF, V1 to V6, high-pass filtered at 0.5 Hz as in [`code/build.py`](code/build.py).

## How the study works

```mermaid
flowchart TB
    A["<b>Other patients</b><br>clear ECGs only"] -- training --> N(["<b>Network</b>"])
    B["<b>Test patient</b><br>doubtful ECG"] --> N
    N --> S["<b>Score</b>"]
    S -- compared with --> C["<b>Same patient</b><br>another ECG, read with certainty"]
```

The network is a small one-dimensional residual network (449,441 parameters) that reads all 12 leads for 10 seconds. Five copies with different random starts are averaged. Test patients were never used for training.

## Results

AUC: 0.5 is guessing, 1.0 is perfect. Brackets show 95 % intervals.

| Test | Patients | Best report or machine baseline | Network |
|---|--:|:-:|:-:|
| Infarct, PTB-XL | 414 | 0.632 [0.578, 0.681] | **0.782** [0.737, 0.826] |
| Infarct, PTB-XL, both ECGs read by a doctor ¹ | 212 | 0.681 [0.604, 0.757] | **0.794** [0.726, 0.854] |
| Hypertrophy, PTB-XL | 197 | 0.537 [0.475, 0.593] | **0.787** [0.715, 0.846] |
| ST-T change, PTB-XL | 121 | 0.575 [0.476, 0.669] | **0.779** [0.686, 0.857] |
| Infarct, MIMIC-IV-ECG, nearest clear ECG ² | 3,994 | 0.704 [0.684, 0.723] | **0.796** [0.779, 0.814] |
| Infarct, MIMIC-IV-ECG, several ECGs agree ² | 2,182 | 0.774 [0.743, 0.800] | **0.888** [0.866, 0.906] |

¹ Network trained only on doctor-read labels. ² Network trained on MIMIC-IV-ECG. The unchanged PTB-XL network reached 0.706 and 0.794 there.

On infarcts diagnosed in hospital (PTB database, 516 recordings), the unchanged network reached 0.929 against healthy people and 0.789 against other heart disease.

<details>
<summary><b>More figures</b>: training, ROC curves, cut-offs, heartbeats, subgroups</summary>

**Training.** More training and more data did not close the gap between clear and doubtful ECGs.
![Loss and AUC during training, and AUC by amount of data](paper/figures/training.png)

**ROC curves of every test**
![Six panels of ROC curves](paper/figures/roc.png)

**Why cut-offs from clear ECGs fail.** Doubtful ECGs settled as “no infarct” do not look like ordinary ECGs without infarct.
![Score distributions, confusion tables and calibration](paper/figures/cutoffs.png)

**Average heartbeats by outcome**
![Average heartbeats in seven leads](paper/figures/beats.png)

**What the network responds to.** Mostly the first 40 ms of the QRS complex.
![Heartbeat map by lead, and AUC with leads hidden](paper/figures/attention.png)

**Subgroups.** Orange rows marked * were not planned.
![AUC in subgroups](paper/figures/subgroups.png)

</details>

## What is in this repository

| Folder | Content |
|---|---|
| [`protocols/`](protocols) | Both plans, written before the tests they describe |
| [`code/`](code) | All scripts (guide below) |
| [`networks/`](networks) | 18 trained networks: main (`net`), `doctor`, three findings (`multi`), `mimic` |
| [`results/`](results) | Every reported number as JSON, and one row per PTB-XL test patient |
| [`paper/`](paper) | Figures as PDF and PNG, and the scripts that make the figures and numbers |
| [`examples/`](examples) | ECGs for the demo |
| [`logs/`](logs), [`sig/`](sig), [`curves/`](curves) | Training logs and curves |

<details>
<summary><b>Guide to the scripts</b></summary>

| Step | Scripts |
|---|---|
| Choose patients | `cohort.py`, `other.py`, `mimic_cohort.py` |
| Prepare signals | `build.py`, `zipr.py`, `mimic_tables.py`, `mimic_get.py` |
| Train | `model.py`, `train.py`, `train2.py`, `curves.py` |
| Main test | `evaluate.py`, `corrected.py`, `report_baseline.py` |
| Other tests | `testA1.py`, `testB.py`, `analyse2.py`, `founder.py`, `lead_hiding.py` |
| Subgroups and figure data | `paper_extra.py`, `ordinary.py`, `subgroups.py`, `sex_check.py`, `figdata.py`, `beats.py` |
| Independent checks | `verify.py`, `recheck.py`, `recheck2.py` |
| Use the networks | `use_network.py`, `demo.py` |

</details>

## Repeat the study

Run everything from the main folder.

```sh
bash run_1_main_study.sh    # downloads PTB-XL, trains the five main networks, runs the main test
bash run_2_more_tests.sh    # downloads PTB, parts of MIMIC-IV-ECG and ECGFounder, then runs all other tests
```

Expect several hours on two CPU cores and several gigabytes of downloads. The data come from public copies on Hugging Face.

**What has been checked:** in a clean copy of this repository, with the data and saved scores in place, the main analysis scripts gave back exactly the numbers in `results/`. The two `run_` files list the steps in the order they were done, but have not been run from start to end in one go. Newly trained networks can differ slightly from the saved ones.

To redraw only the numbers and most figures of the paper, no data are needed:

```sh
cd paper
python make_numbers.py
python make_figures.py training training_other main_results roc cutoffs beats attention subgroups
```

## Limits

- **The answer is a reading, not a diagnosis.** A test against heart MRI or hospital diagnoses is the necessary next step.
- **Often the same reader.** Where both readers are known, the same person read both ECGs in 208 of 223 pairs.
- **Machine against machine.** In MIMIC-IV-ECG a computer program wrote both the doubt and the answer.
- **One test group used several times.** Only the first test on the 414 PTB-XL patients was untouched.
- **Selected patients.** People with several ECGs may differ from others.

## Corrections

Mistakes found during the work, kept here on purpose:

- The first baselines were scored in a way that made them look too weak. After the fix in `corrected.py`, the gain from the network fell from 0.163 to 0.151. `evaluate.py` and `results.json` keep the first version; its network scores are not affected.
- An earlier text said a high score is nearly always right on clear ECGs. That was wrong: 188 of 289 (65 %) were infarcts, against 120 of 204 (59 %) doubtful ones.
- Protocol 1 first gave the wrong recording years for PTB-XL. The correction is noted at its end.

## Data and licences

| Source | Licence | Link |
|---|---|---|
| PTB-XL 1.0.3 | CC BY 4.0 | [10.1038/s41597-020-0495-6](https://doi.org/10.1038/s41597-020-0495-6) |
| MIMIC-IV-ECG 1.0 | ODbL | [10.13026/4nqg-sb35](https://doi.org/10.13026/4nqg-sb35), paper [10.1038/s41597-026-08661-7](https://doi.org/10.1038/s41597-026-08661-7) |
| PTB, from the PhysioNet/CinC Challenge 2021 | CC BY 4.0 | [10.13026/34va-7q14](https://doi.org/10.13026/34va-7q14) |
| ECGFounder | MIT | [10.1056/AIoa2401033](https://doi.org/10.1056/AIoa2401033) |

The code is under the [MIT licence](LICENSE). The full data sets are not included. The parts that come from PTB-XL (example ECGs, traces in the figures, and the patient and ECG numbers in `results/results_settled.csv`) stay under CC BY 4.0; the signals were filtered and resampled. Please cite the data sets if you use them.

## Citation

> Ayari, M. O. (2026). *ECG doubt study: code, protocols, results and trained networks* (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25690723

This DOI points to version 1.0.0, the version behind the paper. GitHub's “Cite this repository” button gives other formats.

## Use of AI

Claude (Anthropic), an AI system, designed, programmed and ran the study and drafted the text at the author's request. The author is responsible for the content.
