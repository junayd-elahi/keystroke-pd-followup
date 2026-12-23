# Parkinson's disease and keystroke dynamics: an audit of identity leakage

For my undergraduate dissertation, I used everyday typing data to investigate whether a model could detect Parkinson's disease (PD). Some of the scores were hard to explain, so I went back to the Tappy dataset and rebuilt the pipeline from scratch.

**Could the model still score highly if I gave each person a random label?**

Yes. When I split the data by monthly record, the same person could appear in training and testing. Across ten five-fold runs, a random forest averaged **0.944 AUC on reported PD status**. Four label shuffles per seed gave 40 runs averaging **0.949**. When I kept each person entirely in one fold, the mean fell to **0.380**. I repeated this with 100 label shuffles, rebuilding the folds using the same ten random seeds each time. The average was **0.497**.

## Why the split matters

Imagine I give someone a random label of 1. Their January typing goes into training and their February typing goes into testing. If the model recognises their typing pattern, it can predict 1 in February without learning anything about Parkinson's.

I wanted to predict PD in people the model had never seen. Recognising a returning participant gives the model a shortcut known as **identity leakage**. To test how much it mattered, I kept each person's last eligible month as their test record and varied how many test participants also contributed an earlier month to training.

## What I found

### More overlap raised the score, even with shuffled labels

Each time I added a test participant's first month to training, I removed another participant with the same label. This kept the training set size and class counts fixed. I repeated the comparison with PD labels shuffled across participants, preserving the overall class counts.

| Test participants also seen in training | Reported PD status (AUC) | Shuffled labels (AUC) |
|---|---:|---:|
| 0 of 98 | 0.411 | 0.444 |
| 25 of 98 | 0.554 | 0.587 |
| 50 of 98 | 0.667 | 0.694 |
| 98 of 98 | 0.887 | 0.909 |

Scores rose at every step in all ten runs for both sets of labels. The table shows mean AUC across ten runs of five-fold cross-validation. Counts reflect rounding within each fold. [View the results for every run](data/matched_dose.csv).

### Typing patterns were consistent across months

For each of the 378 monthly records, I used 18 timing features to find its closest match among the other 377 records. **350 of 378 matches (92.6%)** came from the same participant. A random match would succeed about 1.1% of the time. The median intraclass correlation (ICC) across the 18 features was [0.93](data/icc.csv).

The matches could reflect typing habits, hardware or recording conditions. I couldn't separate those contributions.

### Evidence for PD in unseen participants was inconclusive

| Experiment | Participants | ROC AUC | Permutation result |
|---|---:|---:|---|
| Logistic regression using one summary per person | 131 | 0.513 | Upper-tail p = 0.443 |
| Random forest using monthly records, grouped by person | 98 | 0.380 | Lower-tail p = 0.139 |
| Logistic regression using month-to-month variability, exploratory | 98 | 0.596 | Upper-tail p = 0.139 |

An AUC of 0.50 represents chance ranking. The grouped random forest scored below chance, but [13 of 100 label shuffles](data/grouped_null.csv) scored at least as low using the same ten split seeds. The shuffle file is refreshed each time 08 runs. Across [six minimum typing thresholds](data/thresholds.csv), the one-summary-per-person baseline ranged from 0.513 to 0.553.

The variability score may not reflect typing timing at all. On the same 98 people, two numbers describing how much each person typed per month (the mean and standard deviation of log monthly keystroke counts) scored 0.621 on their own. Adding variability on top of typing volume did not improve on adding averages alone (0.625 versus 0.644). [See all four models](data/potential_solution.csv).

The grouped forest uses all eligible months. The matched experiment uses only the first and last, so their scores for unseen participants are not directly comparable.

**Participant overlap can produce high scores even with arbitrary labels.** This audit cannot establish whether that happened in another study, rule out useful PD information in typing or test whether typing predicts a future diagnosis.

## Data

I used [Tappy Keystroke Data v1.0.0](https://physionet.org/content/tappy/1.0.0/), distributed through PhysioNet under the Open Data Commons Attribution Licence v1.0. Participants reported their own PD status. The raw data are excluded from this repository.

| Analysis | Reported PD | Controls | Total | Inclusion rule |
|---|---:|---:|---:|---|
| Participant baseline | 98 | 33 | 131 | At least 2,000 retained keystrokes per person |
| Monthly experiments | 76 | 22 | 98 | Baseline criteria plus at least two months with 500 retained keystrokes and complete features in each |

The baseline includes 8,948,697 keystrokes. I calculated the mean, median and standard deviation of key hold times for each keyboard side and of the time between key presses for each of four directions (LL, LR, RL and RR).

## Reproduce the analysis

I ran the analysis on Windows with Python 3.14.0. From the repository root, activate a fresh virtual environment and install the pinned dependencies.

```bash
python -m pip install -r requirements.txt
```

Download the [PhysioNet files](https://physionet.org/content/tappy/1.0.0/) and extract both the participant and keystroke archives. In [src/config.py](src/config.py), set `tappy` to the folder containing the two extracted directories. Match `user_dir` and `keys_dir` to their exact names, including capitalisation.

Check the path with `python -m src.00_check`. The original release should report 622 keystroke files.

To reproduce just the matched overlap table, run the following from the repository root. Script 05 imports the feature function from 03 directly.

```bash
python src/01_load.py
python src/02_clean.py
python src/05_typingwindows.py
python src/11_matched_dose.py
```

<details>
<summary>Full pipeline and script order</summary>

Run the scripts below in numerical order, starting with `python src/01_load.py`, but run 13 last because it draws figures from the tables that 08, 10, 11 and 14 write. The numbering skips 09 because the matched experiment in 11 replaced the earlier overlap analysis. Scripts 19 and 23 read the tables from 11 and 12.

| Script | Purpose |
|---|---|
| [01_load.py](src/01_load.py) | Read participant details and keystroke records |
| [02_clean.py](src/02_clean.py) | Filter timing values and apply the 2,000-keystroke threshold |
| [03_features.py](src/03_features.py) | Calculate 18 features per person |
| [04_baseline.py](src/04_baseline.py) | Evaluate the participant baseline with 200 label permutations |
| [05_typingwindows.py](src/05_typingwindows.py) | Calculate the same features by participant and calendar month |
| [06_icc.py](src/06_icc.py) | Estimate how much feature variation occurs between participants |
| [07_reid.py](src/07_reid.py) | Match each monthly record to its nearest neighbour |
| [08_leakage.py](src/08_leakage.py) | Compare splitting individual monthly records and grouping by person, then run the grouped permutation test |
| [10_thresholds.py](src/10_thresholds.py) | Repeat the baseline with thresholds from 250 to 8,000 keystrokes |
| [11_matched_dose.py](src/11_matched_dose.py) | Vary participant overlap while holding training size and class counts fixed |
| [12_potential_solution.py](src/12_potential_solution.py) | Test whether the spread of monthly features carries information about PD, against typing volume alone |
| [13_figures.py](src/13_figures.py) | Draw the three paper figures from the CSV tables into `figures/` (run last) |
| [14_robustness.py](src/14_robustness.py) | Repeat record-wise splits over ten seeds with label permutations, and check the timer pattern and age |
| [15_cohort_flow.py](src/15_cohort_flow.py) | Count participants, keystrokes and months at each cleaning step |
| [16_variance.py](src/16_variance.py) | Split feature variance into status, between-participant and within-participant parts |
| [17_matching.py](src/17_matching.py) | Match first and last months by account, compare matched and unmatched accounts, and test a smaller reference sample |
| [18_copy_label.py](src/18_copy_label.py) | Score the copy-the-closest-label rule and count same-account pairs in record-wise splits |
| [19_pair_changes.py](src/19_pair_changes.py) | Break the matched experiment's ROC-AUC change into test pairs by overlap |
| [20_participant_checks.py](src/20_participant_checks.py) | Bootstrap the pooled participant-level ROC-AUC and repeat it without the conflicting controls |
| [21_adams_control.py](src/21_adams_control.py) | Supplement A: fit the LDA step inside training folds or on all labels |
| [22_sensitivity.py](src/22_sensitivity.py) | Supplement B: record coverage, duplicate events and the most frequent hold times |
| [23_cohorts_and_models.py](src/23_cohorts_and_models.py) | Supplement C: cohort descriptions, model sensitivity and Holm-adjusted p-values |

</details>

The scripts print results to the terminal and write intermediate pickle files and selected CSV tables to `data/`. Script 13 draws the figures into `figures/`. Rerunning them overwrites the corresponding outputs.

Scripts 17 and 19 also write account-level and pair-level tables (`matching_accounts.csv`, `matching_subsample.csv` and `table3_all_pairs.csv`). These stay on your machine and are excluded from the repository by `.gitignore`.

All random steps use fixed seeds: random forests use `random_state=0`, the record-wise and grouped splits use seeds 0 to 9 with five folds, and the matched experiment shuffles labels with seed 100 plus the run number.

## References

- Warwick R. Adams (2017). [Tappy Keystroke Data, version 1.0.0](https://doi.org/10.13026/C2K08D).
- Adams (2017). [Original study of Parkinson's detection from typing](https://doi.org/10.1371/journal.pone.0188226). *PLOS ONE*.
- Saeb et al. (2017). [The need to approximate the use-case in clinical machine learning](https://doi.org/10.1093/gigascience/gix019). *GigaScience*.
- Milne, Farrahi and Nicolaou (2018). [Less is more: univariate modelling to detect early Parkinson's disease from keystroke dynamics](https://doi.org/10.1007/978-3-030-01771-2_28). *Discovery Science*, Lecture Notes in Computer Science.
- Chaibub Neto et al. (2019). [Detecting the impact of subject characteristics on machine learning-based diagnostic applications](https://doi.org/10.1038/s41746-019-0178-x). *npj Digital Medicine*.
- Pollard et al. (2026). [PhysioNet as a global platform for biomedical research](https://doi.org/10.1038/s44360-026-00096-z). *Nature Health*.

## Author

Junayd Elahi | Independent researcher  
