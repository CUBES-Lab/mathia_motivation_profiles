# mathia_motivation_profiles

Analysis code for the LAK 2027 paper **"Towards Motivational Trajectory Models for Digital Learning Environments."**

Israt Naiyer, Leigh M. Harrell-Williams, Philip I. Pavlik Jr., Shelbi Kuhlmann, Alistair Windsor, and Brandon M. Booth (University of Memphis).

The paper asks three questions about students' situational motivation (self-efficacy and three achievement goals) measured repeatedly while they worked in Carnegie Learning's Cognitive Tutor:

- **RQ1.** Does a student's baseline motivational profile predict course grade?
- **RQ2.** Does the rate at which motivation changes (its trajectory) add predictive value beyond the baseline, and does that hold up after accounting for course context and prior-year grade?
- **RQ3.** Can baseline profiles and trajectories be recovered from the tutor's session-level log data alone?

This repository contains **code only**. No data, raw or processed, is included, and none may be added (see [Data](#data)).

## Repository layout

```
.
├── src/              all analysis scripts (Python, R) and one Jupyter notebook
├── data/
│   ├── raw/          data obtained from DataShop and Carnegie Learning (you supply these)
│   ├── restricted/   survey score files available from the authors on request (you supply these)
│   └── processed/    intermediate files written by the scripts
├── results/          result tables, figures and LaTeX (TikZ) figure files written by the scripts
├── requirements.txt          Python packages
└── install_r_packages.R      R packages
```

Everything under `data/` and `results/` is ignored by git except an empty placeholder file in each folder. Processed files and results contain student-level values and must not be committed.

## Data

The study uses the **Hopewell 2011-2012** dataset (DataShop dataset 613, project "Bernacki - Hopewell 2011-2012"), collected with Carnegie Learning's Cognitive Tutor. The dataset is private on DataShop: you need a DataShop account and the data owners' permission before you can download it. Request access from the dataset page: <https://pslcdatashop.web.cmu.edu/DatasetInfo?datasetId=613>.

Under the DataShop and Carnegie Learning terms of use, the data may not be redistributed. Anyone who wants to reproduce these analyses has to obtain the data and agree to those terms themselves.

### `data/raw/`: DataShop and Carnegie Learning files

Put these files here, with the exact names shown:

| File | Source | Used by |
|---|---|---|
| `ds613_student_step_All_Data_1884_2015_0817_114203.csv` | DataShop dataset 613, student-step export ("All Data" sample) | session features, step-count fix, unit mastery |
| `cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv` | Carnegie Learning (course grades, prior-year grade, class membership) | almost every RQ1 and RQ2 script |
| `cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport_Labels.csv` | Carnegie Learning (column labels for the file above) | reference only |
| `ds613_student_problem_All_Data_1884_2015_0817_115751.csv` | DataShop dataset 613, student-problem export | only the notebook `src/analysis_final.ipynb` |

The two `cog_tutor_data` files came from Carnegie Learning along with the dataset. They are not part of the DataShop export. If you have access to dataset 613 but not these files, contact Carnegie Learning or the authors.

### `data/restricted/`: survey score files (available on request)

Some scripts need survey files that are **not available from DataShop**. They were prepared by the research team from the dataset's motivation surveys. Researchers with approved access to DataShop dataset 613 can request them from the authors (contact below). Once you have them, put them here:

| File | Contents | Used by |
|---|---|---|
| `LongitudinalSummedAGQRDatabyUnit.xlsx` | per-student, per-unit summed scale scores for self-efficacy and the achievement-goal subscales (mastery-approach, performance-approach, performance-avoidance) | survey trajectories, RQ1, RQ2, RQ3, per-unit analyses |
| `LongitudinalSummedAGQRDatabyUnit.csv` | CSV copy of the file above | only the notebook |
| `ds613_survey_responses_v2_LEIGHSWORKINGFILE.xlsx` | item-level survey responses, used to link survey student IDs to tutor session IDs | `generate_student_id_map.py` |

### `data/processed/`

The scripts fill this folder as they run (see [Running the analyses](#running-the-analyses)). You don't put anything here yourself.

## Setup

**Python** 3.11 or 3.12 (Python 3.13 isn't supported, because the matplotlib version below has no 3.13 build):

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`tikzplotlib`, which writes the `.tex` figure files, only works with older releases of matplotlib (below 3.8), NumPy (below 2) and webcolors (below 1.14), so `requirements.txt` pins those. It also pins pandas below 3, the major version the code was written for.

**R** (4.x):

```
Rscript install_r_packages.R
```

## Running the analyses

Run every script **from the repository root**, for example `python src/generate_student_id_map.py` or `Rscript src/fit_sumscore_growth_params_hierarchical_clusters.R`. All paths in the code are relative to the root. Run the steps in this order; within a step, the order doesn't matter unless a note says otherwise.

### 1. Preprocessing: `data/raw` and `data/restricted` → `data/processed`

| Script | Writes to `data/processed/` |
|---|---|
| `generate_student_id_map.py` | `student_id_session_map.csv` |
| `export_sumscore_survey_trajectories_by_day.py` | `sumscore_survey_trajectories_by_day.csv` (each student's survey scores indexed by days since their first survey, plus grade and classroom) |
| `generate_session_level_features.py` (needs the ID map) | `session_level_step_data.csv` (behavioral features per tutor session) |
| `compute_corrected_step_count_by_session.py`, then `swap_step_count_into_session_features.py` | `corrected_step_count_by_session.csv`, then `session_level_step_data_step_count_fixed.csv` (session features with a corrected step count; the RQ3 input) |
| `join_session_level_step_data_with_surveys.py` | `session_level_step_data_with_surveys.csv` |
| `compute_unit_mastery_metrics.py` | `unit_mastery_summary.csv` |

### 2. Motivational trajectory models (R)

| Script | Purpose |
|---|---|
| `fit_sumscore_growth_params_hierarchical_clusters.R` | Fits a per-construct linear mixed-effects growth model of survey score over days, with classroom (and its interaction with time) as a fixed effect and a random intercept and slope per student, and writes each student's baseline and slope estimates (BLUPs) to `growth_mixture_hierarchical_sumscore_blups_<construct>.csv`. It also clusters the estimates and writes class assignments and cluster-quality metrics. **Most later steps need these files.** |
| `fit_sumscore_growth_unit_adjusted.R` | Robustness check: adds curriculum unit as a random effect and compares the trajectory estimates. |
| `tabulate_classroom_counts_baseline_sample.R` | Prints sample sizes by classroom for the analysis sample. |
| `plot_cluster_quality_metrics.py` | Plots the cluster-quality metrics against the number of clusters. |

### 3. RQ1: baseline profile and course grade

- `rq1_joint_multidim_baseline_grade_test.py`: joint baseline profile (all four constructs) predicting final grade.
- `rq1_raw_finalmath_direct.py`: per-construct tests (regression, median split, k-means split) with Holm and Benjamini-Hochberg correction.
- `rq1_sumscore_blup_predicts_grade_regression.py`, `rq1_sumscore_hierarchical_grade_test.py`, `bch_corrected_sumscore_hierarchical_grade_test.py`: grade tests on the growth-model estimates and cluster memberships, including a bias-corrected (BCH) version.
- `baseline_selfeff_split_vs_kmeans.py`: baseline self-efficacy groups and grade distributions.

### 4. RQ2: trajectory beyond baseline

- `rq2_baseline_vs_trajectory_incremental_grade_test.py`, `rq2_joint_multidim_baseline_vs_trajectory_grade_test.py`: does adding trajectories improve on the baseline-only model (per construct and joint)?
- `rq2_joint_multidim_classroom_prior_grade_robustness_test.py`: the same test, controlling for classroom and prior-year grade.
- `rq2_trajectory_pace_confound_test.py`: checks whether trajectory estimates just reflect how fast a student moved through the course.
- `rq_out_of_sample_course_generalization_cv.R`: out-of-sample cross-validation across students and across courses (refits the growth models within each training fold).
- `detect_trajectory_crossover_students.py`: counts students whose trajectory crosses their classroom's average trajectory.

### 5. RQ3: predicting profiles from tutor logs

These need `session_level_step_data_step_count_fixed.csv`, `student_id_session_map.csv`, and the BLUP files from step 2.

- `rq3_predict_baseline_configuration_from_early_trace_rf.py`: random forest predicting the baseline profile from early sessions.
- `rq3_predict_configuration_and_trajectory_from_trace_so_far_rf.py`: prediction from all sessions up to each day cutoff.
- `rq3_predict_configuration_and_trajectory_functional_features_multimodel.py`: summary-over-time features with random forest, gradient boosting, ElasticNet and SVR models.
- `rq3_predict_configuration_and_trajectory_nested_cv_tuned_rf.py`: the same task with nested cross-validated hyperparameter tuning.

### 6. Per-unit and descriptive analyses

- `plot_per_unit_distributions.py`: per-unit changes in each survey scale, compared against a null distribution. Writes `results/t_heatmap_grouped.tex` and `data/processed/unit_survey_{t,p}_stats.csv`. Opens interactive plot windows.
- `recompute_per_unit_significance_split_and_corrected.py`: the per-unit tests with multiple-comparison correction.
- `plot_before_after_unit_heatmap.py`: before/after-unit heatmap.
- `correlate_mastery_and_tstats.py`: correlates unit mastery with the per-unit statistics. Run it after `compute_unit_mastery_metrics.py` and `plot_per_unit_distributions.py`.
- `plot_avg_problems_per_session_hist.py`: writes `results/hist_avg_problems_per_session.tex`.

### Notebook

`src/analysis_final.ipynb` is earlier exploratory preprocessing of the summed survey scores (score changes between units, knowledge-component counts, unit completion). None of the scripts above use its output. It writes working copies to `data/processed/`. One cell reads a `_copy_2` file; create that file by running the first cell's `copy_csv` with `suffix="_copy_2"`.

## Citing

If you use this code, please cite the paper (full reference to be added once it is published):

```
Naiyer, I., Harrell-Williams, L. M., Pavlik, P. I., Jr., Kuhlmann, S., Windsor, A., & Booth, B. M. (2027).
Towards Motivational Trajectory Models for Digital Learning Environments. LAK 2027.
```

Work that uses the Hopewell data must also follow the data providers' terms, including:

- acknowledging Carnegie Learning and citing Ritter, S., Anderson, J. R., Koedinger, K. R., & Corbett, A. (2007). The Cognitive Tutor: Applied research in mathematics education. *Psychonomic Bulletin & Review, 14*(2), 249–255;
- citing DataShop dataset 613 as listed on its DataShop page;
- reporting results only in summary or statistical form, never individual students' data, and never identifying students, teachers or schools.

## Contact

Data requests and questions: Brandon M. Booth, <brandon.m.booth@gmail.com>.

## License

The code is released under the [MIT License](LICENSE). The license covers this repository's code only. It does not cover the Hopewell data or any data derived from it, which remain under the DataShop and Carnegie Learning terms of use.
