# Individual Differences in Sleep Architecture Among Healthy Adults
## The Slow Wave to REM Gradient and a Spectral Comparison of REM Sleep With Waking Valence

[![Paper Preprint](https://img.shields.io/badge/Zenodo-Paper%20Preprint%20v2-87CEEB?logo=zenodo)](https://doi.org/10.5281/zenodo.25062735)


**Version 2.** This README and the paper describe the second release of this project (Zenodo v2). The first release (v1) is linked under Paper. See Version 2 notes below for what changed.

---

**Author:** Shlok Khare | UC Davis | B.S. Cognitive Science & Computer Science, Minor Psychology

---

## What This Project Is

This project uses the Sleep EDF Expanded Cassette (SC) study, a public polysomnography dataset from PhysioNet with home recordings of healthy adults aged 25 to 101, to describe how the shift from slow wave sleep (SWS) early in a recording to REM sleep later in a recording differs between people, and to compare the frequency bands a stage classifier uses for REM with the bands that carried a weak valence signal in waking EEG. Healthy adult results are meant as a baseline for later work on clinical and developmental groups such as insomnia, depression, and aging. The project draws no clinical conclusion.

The pipeline maps Rechtschaffen and Kales annotations to the five class AASM system and extracts 47 features per 30 second epoch from EEG (Fpz Cz and Pz Oz), horizontal EOG, and submental EMG. Features span six frequency bands (delta 0.5 to 4 Hz, theta 4 to 8 Hz, alpha 8 to 13 Hz, sigma 11 to 16 Hz, beta 13 to 30 Hz, gamma 30 to 40 Hz), a slow oscillation band (0.5 to 1 Hz), time domain statistics, and EOG and EMG markers. An SVM classifier (RBF kernel, balanced class weights, leave one subject out cross validation) produces predicted stage sequences. Permutation importance in a one versus rest setup shows which bands the fitted model uses for each stage. The REM importance profile is then compared, descriptively, with single band accuracies from the companion waking study (Khare, 2026).

One property of the pipeline shapes every result. The code cuts one 30 second epoch at the onset of each scored hypnogram segment and does not use segment durations. Stage shares therefore count segments and not minutes, and "first half" and "second half" mean position in the sampled sequence and not clock time. Recomputing with every 30 second epoch of each recording would test whether the findings hold in time.

---

## Paper

**Individual Differences in Sleep Architecture Among Healthy Adults: The Slow Wave to REM Gradient and a Spectral Comparison of REM Sleep With Waking Valence**
Shlok Khare, UC Davis, 2026.

Source: `paper/paper.tex` (compiled to `paper/paper.pdf`).

Version 2 (this release): [https://doi.org/10.5281/zenodo.25062735](https://doi.org/10.5281/zenodo.25062735)

Version 1 (earlier release, superseded): [https://doi.org/10.5281/zenodo.20857850](https://doi.org/10.5281/zenodo.20857850)

---

## Version 2 Notes

**What changed from v1.** The paper was rewritten and its claims were narrowed to what the data support.
- Title and abstract were rewritten, and mechanism language (representational reorganization, the synaptic homeostasis constraint) was removed.
- The cohort description was corrected: healthy adults aged 25 to 101 with recordings of about 20 hours, 78 people, 2 without a first night (SC36, SC52) and 7 dropped for too few clean epochs, leaving N = 69.
- The epoch construction is now stated as the code does it (one 30 second epoch at each hypnogram segment onset), so shares count segments, positions are not clock time, and time based norms were removed.
- The lead result is now the modest SWS to REM association (r = .35, p = .003), with the r = .77 value explained as partly built in and the artifact free check (r = .23, p = .056) reported.
- The REM theta and waking valence comparison is descriptive only (in sample importance, no statistics), and the companion study result is reported as it now stands.
- Method details were matched to the code, two reference errors were fixed (Chauvette DOI, Phan author list), the main text keeps 3 figures and the supplement holds the rest, and the title now reads "Among Healthy Adults".

**Possible mishaps.** The notebooks were not re-run for v2, so the repo holds the v1 outputs plus the notebook edits, and a re-run may give slightly different numbers or plots. The scatter and SWS trajectory plots in `paper/figures/` are the original images with the old working titles cropped off. The importance heatmap, the group hypnogram and the early and late REM importance plot were redrawn at print size from values read off the earlier figures, because the raw results were not available at that step. Patch 6 in `notebooks/07.5_fix.ipynb` regenerates all five from `data/results`. Every number in the paper comes from the analysis outputs, not from the redrawn figures.

---

## Dataset

**Sleep EDF Expanded (sleep-edfx)**
- Source: [physionet.org/content/sleep-edfx](https://physionet.org/content/sleep-edfx/) (free via PhysioNet)
- Format: EDF PSG and hypnogram files, Cassette (SC) study
- 78 healthy people aged 25 to 101 who took no sleep related medication, with home recordings of about 20 hours (two nights each)
- Signals: EEG Fpz Cz, EEG Pz Oz, horizontal EOG, submental EMG
- Annotations: Rechtschaffen and Kales (1968), mapped to five class AASM (Wake, N1, N2, N3, REM)
- Final analytic sample: N=69 (SC36 and SC52 have no night 1 recording, leaving 76 first night recordings; SC06, SC08, SC27, SC34, SC43, SC72, SC82 excluded for fewer than 60 clean epochs)
- 6,452 clean epochs across 47 features after artifact rejection (150 µV peak to peak threshold)
- Age was not kept in the pipeline and is not analyzed

```
data/
├── SC/              # Raw per-subject NPZ files (76 subjects loaded)
└── SC_filtered/     # Bandpass-filtered epoch arrays
```

---

## Project Structure

```
cnsp-sleep/
├── data/
│   ├── SC/                       # Raw per-subject NPZ files
│   ├── SC_filtered/              # Bandpass-filtered epoch arrays
│   ├── features/
│   │   ├── feature_matrix.npz    # (6452, 47) clean epoch feature matrix
│   │   └── feature_names.txt     # 47 feature names in column order
│   ├── results/
│   │   ├── loso_svm.npz          # SVM LOSO per-fold results
│   │   ├── loso_rf.npz           # RF LOSO per-fold results
│   │   ├── importance.npz        # Per-stage permutation importance
│   │   ├── cycle_metrics.csv     # Per-subject cycle detection output
│   │   ├── temporal_metrics.csv  # Half sequence SWS and REM proportions per subject
│   │   ├── null_rf.npy           # RF permutation null distribution (100 permutations)
│   │   ├── results_summary.json  # Aggregated classifier metrics
│   │   └── predicted_hypnograms/ # Per-subject predicted and true label arrays
│   └── metadata.csv              # Subject-level epoch and artifact counts
├── figures/                      # Working figures from the notebooks
├── paper/
│   ├── paper.tex                 # Current paper (APA 7 layout)
│   ├── paper.pdf                 # Compiled paper
│   └── figures/                  # Figures used in the paper (see Version 2 notes)
├── notebooks/
│   ├── 01_data.ipynb             # Data loading, R&K to AASM mapping, EDA
│   ├── 02_feature.ipynb          # Feature extraction across 47 features and 4 channels
│   ├── 03_analysis.ipynb         # Macrostructural and temporal analysis
│   ├── 04_model.ipynb            # LOSO classifier training and evaluation
│   ├── 05_results.ipynb          # Results compilation and figure generation
│   ├── 06_extra.ipynb            # ST sub-study comparison and supplementary analyses
│   ├── 07_fix.ipynb              # Post-review computational corrections (8 fixes)
│   └── 07.5_fix.ipynb            # Additional patches including scatter regeneration and clean, print sized paper figures (Patch 6)
├── src/
│   ├── cycle_detect.py           # NREM-REM cycle state machine parser
│   ├── features.py               # Welch PSD, band power, time-domain, EOG/EMG extraction
│   ├── importance.py             # Permutation importance, one-vs-rest per stage
│   ├── models.py                 # SVM, RF, LOSO loop, null distribution testing
│   └── preprocess.py             # Bandpass filtering, artifact flagging, epoch arrays
└── physionet.org/                # Downloaded Sleep-EDF Expanded source files
```

---

## Research Questions

Two questions organized the analysis. Each is listed with its answer.

**Question 1:** Is the within sequence gradient from SWS to REM consistent between people, and do people with more SWS early show more REM growth later?

*The gradient appeared in most people. SWS fell and REM rose from the first half to the second half of the sampled sequence in 58 of 69 and 55 of 69 people. First half SWS correlated modestly with REM rise (r=.35, p=.003, about 12% of variance), and the link weakened on artifact free epochs (r=.23, p=.056). It counts as unsettled. Eleven people showed no SWS decline and began with little SWS. The data cannot say why, and no claim about synaptic homeostasis is made.*

**Question 2:** Which frequency bands does the stage classifier rely on for REM, and how does that compare with the waking valence result?

*Theta led REM importance by an order of magnitude (.063 against .002 for beta), as expected because theta helps define REM in standard scoring. Beta and gamma had low importance for REM, and they were the bands with a weak valence signal in the companion study. The two analyses rank different quantities and carry no statistics, so the comparison is suggestive at most.*

---

## Results

### Classification Performance (SVM Primary, LOSO, N=69)

| Stage | F1 | Recall | Precision |
|-------|-----|--------|-----------|
| Wake  | .549 | .700 | .452 |
| N1    | .536 | .457 | .648 |
| N2    | .648 | .581 | .734 |
| N3    | .737 | .904 | .622 |
| REM   | .496 | .628 | .409 |
| **Macro F1** | **.593** | | |
| **Kappa**    | **.486** | | |

RF LOSO: macro F1 .559, kappa .483. RF permutation null: observed .559 above all 100 permuted runs (null 95th percentile .167, p < .01). A classifier that predicts from class frequencies scored macro F1 .104. Published deep learning stagers (DeepSleepNet, XSleepNet) use full sequences of epochs and are not comparable with this pipeline. The classifier serves as the instrument for the half sequence and spectral analyses. Its labels are not expert scoring, so stage errors enter every downstream number.

### Band Importance: REM and Waking Valence (Khare, 2026)

| Band  | REM importance | Waking valence accuracy |
|-------|----------------|-------------------------|
| Delta | .0136 | not tested |
| Theta | .0628 | .495 |
| Alpha | .0018 | .504 |
| Sigma | .0123 | not tested |
| Beta  | .0021 | .537 |
| Gamma | .0033 | .543 |

REM importance is the mean drop in REM F1 when a band's features are shuffled (SVM fitted on all 69 people, in sample, no statistics). Valence accuracy comes from single band classifiers for unseen people in the companion study, where beta and gamma reached permutation p = .015 each, which did not survive correction across 12 tests (adjusted p = .090). Gamma here is 30 to 40 Hz and in the companion study 30 to 45 Hz.

### Primary Findings

**Finding 1 (gradient):** SWS fell from .280 to .123 (W = 1880, p < .001) and REM rose from .042 to .093 (W = 186, p < .001) between the first and second half of the sampled sequence. SWS fell in 58 of 69 people (84.1%) and REM rose in 55 of 69 (79.7%).

**Finding 2 (modest association):** First half SWS predicted REM rise (r=.35, p=.003, about 12% of variance). On artifact free epochs the link was weaker (r=.23, p=.056). First half SWS also correlated with SWS decline (r=.77), but the decline measure contains first half SWS, so that value is partly built in.

**Finding 3 (REM spectrum):** Theta power led REM importance, as scoring rules make likely. Beta and gamma had low importance. The comparison with waking valence is suggestive at most.

**Finding 4 (early and late REM):** Beta and gamma combined importance was .0149 in the first half and .0117 in the second half, and theta importance was .079 against .054, based on 214 early and 377 late REM epochs. Values are in sample and carry no statistics.

**Finding 5 (no SWS decline):** Eleven people (15.9%) showed no SWS decline, with first half SWS of .063 against .321 in the 58 people whose SWS fell (Mann Whitney U = 64, p < .001). Older age, sampling at segment starts, and ordinary variation between people are all possible explanations.

**Limits:** Stage labels come from a classifier (macro F1 .593, kappa .486, REM F1 .496). Epochs sample the start of each scored segment, so first REM latency (18.5 minutes, SD = 11.8) and the halves are not clock time and cannot be compared with clinical norms. The REM rise result depends on keeping artifact flagged epochs, because 62.9% of N3 epochs carried a flag. Age (25 to 101) was not analyzed. Each person contributes one night. The data hold no memory measure, so no result speaks to memory consolidation.

---

## Dependencies

```
numpy
scipy
scikit-learn
mne
matplotlib
seaborn
pingouin
jupyter
```

---

## Citation

If you use this code or build on this work, please cite:

```
Khare, S. (2026). Individual Differences in Sleep Architecture Among Healthy Adults:
The Slow Wave to REM Gradient and a Spectral Comparison of REM Sleep With Waking Valence
(Version 2). Zenodo. https://doi.org/10.5281/zenodo.25062735
```
