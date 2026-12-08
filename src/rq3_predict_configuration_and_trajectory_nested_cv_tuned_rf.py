"""rq3_predict_configuration_and_trajectory_nested_cv_tuned_rf.py

RQ3, tuned pass (2026-09-19) -- per Brandon's plan ("start with the basic one, fine-tune later once
we know whether there's a signal"). The untuned run (`rq3_predict_configuration_and_trajectory_from_
trace_so_far_rf.py`) came back negative across the board: every one of 40 (cutoff x construct x
target) combinations had a negative R^2, and RandomForest never beat a plain predict-the-mean
baseline. There was also no trend across cutoffs -- accuracy didn't climb as more data was added,
which argues against "just needs more data" and for "no signal in this feature set at this scale,"
at least under the untuned model.

Before calling that final: an untuned RandomForestRegressor (default settings -- unlimited tree
depth, min_samples_leaf=1) can genuinely overfit noise at this sample size (~85-110 usable students
per test) and end up MORE pessimistic than a properly-regularized model, so it's worth checking
whether tuning changes the answer before treating the untuned null as the real one.

## Nested cross-validation, and why it's needed now (it wasn't before)

The untuned script used plain K-fold CV because there was nothing to tune -- one fixed model,
evaluated honestly. Once hyperparameters are being searched (tree depth, minimum leaf size, how many
features each split considers), the search itself needs its own inner CV loop, separate from the
outer loop used to report the final score -- otherwise the same folds that picked the best-looking
settings would also grade them, which is optimistic. So each outer fold here does its own internal
3-fold grid search (on that fold's training data only) to pick hyperparameters, refits with the
winning combination, and is scored on the outer fold's held-out data it never touched during tuning.
That's what "nested CV" means and why this script is structured as an explicit outer-fold loop rather
than a single call to cross_val_predict.

## Scope: the "use everything" cutoff only, by default

Tuning multiplies the work a lot -- roughly (grid size) x (inner folds) extra RandomForest fits per
outer fold. Doing that across all 5 day-cutoffs from the untuned script would take a long time for
comparatively little value: if tuning surfaces nothing new even at the most information-rich cutoff
(all available trace data), the shorter cutoffs are extremely unlikely to look better. So this script
defaults to the "all data" cutoff only -- direct evidence for "does tuning change piece (1)'s answer."
Set RUN_FULL_CUTOFF_SWEEP = True to extend the same tuned approach across all 5 cutoffs afterward,
only once this narrower check is done.

## Output

`rq3_nested_tuned_results.csv` -- one row per (construct x target), each cutoff run: n, tuned
RandomForest CV R^2/correlation vs. the same-fold predict-the-mean baseline, plus the most frequently
selected hyperparameters across the outer folds (a rough diagnostic -- if every fold picks a shallow
tree / large min_samples_leaf, that's a sign the untuned defaults really were overfitting noise;
if nothing changes the R^2 either way, that argues the null is not a tuning artifact).
"""
import time

import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import pearsonr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

np.random.seed(42)

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
TARGET_COLS = {"configuration": "RandomIntercept_z", "trajectory": "RandomSlope_z"}
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"

# 2026-09-19: switched to the step-count-fixed file (see compute_corrected_step_count_by_session.py /
# swap_step_count_into_session_features.py) -- "Step Count Session" was a constant in the original
# file due to a session_df.shape[1] vs shape[0] bug in generate_session_level_features.py, so it
# carried zero information (among the CORE_FEATURE_COLS below) in every prior RQ3 run.
TRACE_CSV = "data/processed/session_level_step_data_step_count_fixed.csv"
ID_MAP_CSV = "data/processed/student_id_session_map.csv"

DAY_CUTOFFS_ALL = [5, 13, 25, 50, 100000]
RUN_FULL_CUTOFF_SWEEP = False  # False = "all data" cutoff only (see header); True = all 5 cutoffs

OUTER_FOLDS = 5
INNER_FOLDS = 3
N_ESTIMATORS = 200  # fixed, not tuned -- more trees mainly reduces variance, doesn't add overfitting
RANDOM_STATE = 42
MIN_USABLE_N = 20

# Kept deliberately small (12 combos) -- this is nested CV, so the real cost is
# (grid size) x (inner folds) x (outer folds) RandomForest fits per construct/target. A smoke test
# against synthetic data of this project's real size showed one (construct, target) evaluation taking
# roughly 100s in a resource-constrained sandbox with a much larger grid; this trims that down by
# more than half while still covering the dimension that matters most (tree depth -- the untuned
# script used unlimited depth, the leading suspect for overfitting noise at this sample size).
PARAM_GRID = {
    "rf__max_depth": [4, None],
    "rf__min_samples_leaf": [1, 4, 10],
    "rf__max_features": ["sqrt", 1.0],
}

CORE_FEATURE_COLS = [
    "Delay Session Start Time (sec)",
    "Step Duration (sec) Session Mean", "Step Duration (sec) Session Std",
    "Correct Step Duration (sec) Session Mean", "Correct Step Duration (sec) Session Std",
    "Error Step Duration (sec) Session Mean", "Error Step Duration (sec) Session Std",
    "First Attempt Correct Session Percentage Mean",
    "Incorrect Step Session Mean", "Incorrect Step Session Std",
    "Hints Step Session Mean", "Hints Step Session Std",
    "Correct Step Session Mean", "Correct Step Session Std",
    "Error To Correct Step Duration Mean", "Error To Correct Step Duration Std",
    "Problem Count Session", "Step Count Session",
    "Num Unique KCs So Far", "Num Unique Units So Far",
]


def LoadTargets():
    targets = {}
    for construct in CONSTRUCTS:
        df = pd.read_csv(BLUP_CSV_TEMPLATE % construct)
        df = df[["StudentId", "RandomIntercept_z", "RandomSlope_z"]].dropna()
        targets[construct] = df
    return targets


def LoadTraceWithDeltaDays():
    trace = pd.read_csv(TRACE_CSV, low_memory=False)
    trace = trace.rename(columns={"Student Id": "Anon Student Id"})
    trace["Session End Time"] = pd.to_datetime(trace["Session End Time"], errors="coerce")
    trace = trace.dropna(subset=["Session End Time", "Anon Student Id"])

    id_map = pd.read_csv(ID_MAP_CSV)
    trace = trace.merge(id_map, on="Anon Student Id", how="inner")
    trace = trace.rename(columns={"Session Id": "StudentId"})

    trace = trace.sort_values(["StudentId", "Session End Time"])
    first_time = trace.groupby("StudentId")["Session End Time"].transform("min")
    trace["DeltaDays"] = (trace["Session End Time"] - first_time).dt.total_seconds() / 86400.0

    print(f"Students with trace data reconciled to a Session Id: {trace['StudentId'].nunique()}")
    return trace


def SnapshotAsOfCutoff(trace, cutoff_days):
    within = trace[trace["DeltaDays"] <= cutoff_days].copy()
    n_sessions_so_far = within.groupby("StudentId").size().rename("NSessionsSoFar")
    within = within.sort_values(["StudentId", "Session End Time"])
    snapshot = within.groupby("StudentId", as_index=False).last()
    snapshot = snapshot.merge(n_sessions_so_far, on="StudentId", how="left")
    return snapshot


def GetFeatureColumns(df):
    feats = [c for c in CORE_FEATURE_COLS if c in df.columns] + ["NSessionsSoFar"]
    return [f for f in feats if f in df.columns]


def EvaluateNestedTuned(data, feature_cols, target_col):
    d = data.dropna(subset=[target_col]).reset_index(drop=True)
    X = d[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = d[target_col].astype(float)
    n = len(d)
    if n < MIN_USABLE_N:
        return {"n": n, "usable": False}

    n_outer_folds = min(OUTER_FOLDS, n)
    outer_cv = KFold(n_splits=n_outer_folds, shuffle=True, random_state=RANDOM_STATE)
    inner_cv = KFold(n_splits=INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    rf_preds = np.full(n, np.nan)
    dummy_preds = np.full(n, np.nan)
    best_params_per_fold = []

    for train_idx, test_idx in outer_cv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("rf", RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)),
        ])
        grid = GridSearchCV(pipe, PARAM_GRID, cv=inner_cv, scoring="r2", n_jobs=-1)
        grid.fit(X_train, y_train)
        rf_preds[test_idx] = grid.predict(X_test)
        best_params_per_fold.append({
            k.replace("rf__", ""): v for k, v in grid.best_params_.items()
        })

        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X_train, y_train)
        dummy_preds[test_idx] = dummy.predict(X_test)

    rf_r2, dummy_r2 = r2_score(y, rf_preds), r2_score(y, dummy_preds)
    rf_corr = pearsonr(y, rf_preds)[0] if np.std(rf_preds) > 0 else np.nan
    dummy_corr = pearsonr(y, dummy_preds)[0] if np.std(dummy_preds) > 0 else np.nan

    modal_params = {}
    for key in ["max_depth", "min_samples_leaf", "max_features"]:
        vals = [str(p[key]) for p in best_params_per_fold]
        modal_params[key] = Counter(vals).most_common(1)[0][0]

    return {
        "n": n, "usable": True, "n_outer_folds": n_outer_folds,
        "rf_cv_r2": rf_r2, "dummy_cv_r2": dummy_r2,
        "rf_cv_corr": rf_corr, "dummy_cv_corr": dummy_corr,
        "modal_max_depth": modal_params["max_depth"],
        "modal_min_samples_leaf": modal_params["min_samples_leaf"],
        "modal_max_features": modal_params["max_features"],
        "best_params_per_fold": best_params_per_fold,
    }


def main():
    targets = LoadTargets()
    trace = LoadTraceWithDeltaDays()

    cutoffs = DAY_CUTOFFS_ALL if RUN_FULL_CUTOFF_SWEEP else [100000]
    print(f"Running nested-CV tuned RandomForest over {len(cutoffs)} cutoff(s) "
          f"({'full sweep' if RUN_FULL_CUTOFF_SWEEP else 'all-data cutoff only, see script header'}).")

    rows = []
    for cutoff in cutoffs:
        label = "all data (no limit)" if cutoff >= 100000 else f"first {cutoff} days"
        print(f"\n==== Cutoff: {label} ====")
        snapshot = SnapshotAsOfCutoff(trace, cutoff)
        feature_cols = GetFeatureColumns(snapshot)
        print(f"  Students with a trace snapshot at this cutoff: {snapshot['StudentId'].nunique()}")

        for construct in CONSTRUCTS:
            data = snapshot.merge(targets[construct], on="StudentId", how="inner")
            for target_name, target_col in TARGET_COLS.items():
                t0 = time.time()
                result = EvaluateNestedTuned(data, feature_cols, target_col)
                elapsed = time.time() - t0
                result.update({"cutoff_days": cutoff, "cutoff_label": label,
                                "construct": construct, "target": target_name})
                rows.append(result)
                if result["usable"]:
                    print(f"  [{elapsed:5.1f}s] {construct:8s} {target_name:14s} n={result['n']:3d}  "
                          f"tuned RF R^2={result['rf_cv_r2']:+.3f} (mean-baseline {result['dummy_cv_r2']:+.3f})  "
                          f"corr={result['rf_cv_corr']:+.3f}  "
                          f"modal depth/leaf/feat={result['modal_max_depth']}/"
                          f"{result['modal_min_samples_leaf']}/{result['modal_max_features']}")
                else:
                    print(f"  {construct:8s} {target_name:14s} n={result['n']:3d}  "
                          f"-- fewer than {MIN_USABLE_N}, skipped")

    results_df = pd.DataFrame([{k: v for k, v in r.items() if k != "best_params_per_fold"} for r in rows])
    results_df.to_csv("results/rq3_nested_tuned_results.csv", index=False)
    print("\nWrote results/rq3_nested_tuned_results.csv")

    print("\nDone. Compare rf_cv_r2 here against the untuned script's rf_cv_r2 at the same cutoff/"
          "construct/target. If tuning doesn't move the needle (still negative, still below the mean-"
          "baseline), that's good evidence the untuned null wasn't an overfitting artifact -- a real "
          "negative finding for RQ3 with this feature set. If tuning meaningfully improves some "
          "combinations, the modal hyperparameters printed above say which regularization mattered "
          "(e.g. a shallow modal max_depth means the untuned unlimited-depth trees really were "
          "overfitting).")


if __name__ == "__main__":
    main()
