"""rq3_predict_configuration_and_trajectory_functional_features_multimodel.py

RQ3, robustness pass (2026-09-19) -- before calling the RQ3 null a real finding, Brandon raised two
concrete due-diligence questions the paper needs to be able to answer:

  1. "It's unclear to me how we're aggregating the features over time. I assume we have feature
     functionals being used for aggregation purposes." -- Not quite, and this is a real gap. Every
     earlier RQ3 script (untuned and tuned) used a SNAPSHOT design: for a given cutoff, take that
     student's single most recent session and use THAT session's own within-session stats (its own
     mean hint rate, its own mean step duration, etc.) as the feature vector. Only NSessionsSoFar and
     the two "so far" cumulative columns (unique KCs/units seen) actually summarize the student's
     whole history up to the cutoff -- everything else is one noisy observation, not a functional of
     the time series. This script fixes that: for each of the ~17 per-session behavioral stats, it
     computes five functionals (mean, std, min, max, linear trend) across ALL of that student's
     sessions up to the cutoff, not just the last one.
  2. "Should we be testing some other models like support vector regressor or something else?" --
     Yes. Testing RandomForest alongside three complementary model families with very different
     inductive biases: ElasticNet (linear, heavily regularized, the hardest of the four to overfit --
     if even this shows the same weak pattern MAP-configuration showed, that's more convincing than
     RF alone showing it; if only RF shows anything, that's a flag for overfitting, not signal), SVR
     with an RBF kernel (a different way of capturing nonlinearity than tree splits), and Gradient
     Boosting (shallower, shrinkage-regularized trees -- less prone to the overfitting the untuned
     RandomForest showed, a useful cross-check against RF's specific inductive bias).

Deliberately NOT using a foundation/pretrained model here -- this is small (~100-130 students),
tabular, per-student aggregate data, not the sequence-modeling regime those are built for; there's no
clear role for one.

## Scope

Same "all data" cutoff only, for the same reason as the tuned script -- this is about checking
whether a better feature representation and a wider set of models changes the answer at the most
information-rich setting before spending the (larger) compute on a full cutoff sweep with all of
this. Plain K-fold CV, not nested/tuned, matching the same "basic first" step this project has used
for every new method -- if any of these four models shows real promise here, THAT one gets the
nested-tuning treatment next, the same way RandomForest did.

## Output

`rq3_functional_features_multimodel_results.csv` -- one row per (model x construct x target): n,
cross-validated R^2 and Pearson correlation, and the same two metrics for the predict-the-mean
baseline computed on the identical folds.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

np.random.seed(42)

# ElasticNetCV's coordinate-descent solver was hitting its iteration cap on some (fold x alpha x
# l1_ratio) combinations along its internal regularization path -- expected with 93 correlated
# functional features (mean/std/min/max/trend of the same underlying stat are not independent) and
# only ~100-130 students, and harmless to the final answer (the path search explores many alpha
# values; a handful not fully converging doesn't change which one CV picks as best), but it was
# flooding the console. Raising max_iter/tol below should make most of these resolve for real rather
# than just silencing them; this filter catches whatever's still left over.
warnings.filterwarnings("ignore", category=ConvergenceWarning)

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
TARGET_COLS = {"configuration": "RandomIntercept_z", "trajectory": "RandomSlope_z"}
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"

# 2026-09-19: switched to the step-count-fixed file (see compute_corrected_step_count_by_session.py /
# swap_step_count_into_session_features.py) -- "Step Count Session" was a constant in the original
# file due to a session_df.shape[1] vs shape[0] bug in generate_session_level_features.py, so it (and
# its mean/std/min/max/trend functionals below) carried zero information in every prior RQ3 run.
TRACE_CSV = "data/processed/session_level_step_data_step_count_fixed.csv"
ID_MAP_CSV = "data/processed/student_id_session_map.csv"

CUTOFF_DAYS = 100000  # "all data" only -- see header for why

N_FOLDS = 5
RANDOM_STATE = 42
MIN_USABLE_N = 20

# The per-session behavioral stats -- previously used as a single-session snapshot; now aggregated
# with five functionals each across every session up to the cutoff.
RAW_SESSION_STAT_COLS = [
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
]
FUNCTIONALS = ["mean", "std", "min", "max", "trend"]

# These are already cumulative-to-date in the raw data (a running count), so they're taken from the
# chronologically last pre-cutoff session as-is, not aggregated across sessions like the stats above.
CUMULATIVE_STATE_COLS = ["Num Unique KCs So Far", "Num Unique Units So Far"]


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


def LinearTrend(values):
    """Slope of a per-session stat across session order (not calendar time -- session INDEX, so a
    student with 3 sessions gets a trend over 3 points regardless of how spread out in time they
    were). NaN if fewer than 2 non-missing sessions -- imputed later like any other missing value."""
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return np.nan
    x = np.arange(len(values))
    return np.polyfit(x, values, 1)[0]


def AggregateFeatureFunctionals(trace, cutoff_days):
    """For each student, functionals (mean/std/min/max/trend) of each per-session stat across ALL of
    their sessions up to the cutoff -- replaces the earlier scripts' single-last-session snapshot."""
    within = trace[trace["DeltaDays"] <= cutoff_days].copy()
    within = within.sort_values(["StudentId", "Session End Time"])

    rows = []
    for student_id, g in within.groupby("StudentId"):
        row = {"StudentId": student_id, "NSessionsSoFar": len(g)}
        for col in RAW_SESSION_STAT_COLS:
            if col not in g.columns:
                continue
            vals = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            row[f"{col} :: mean"] = np.nanmean(vals) if np.any(~np.isnan(vals)) else np.nan
            row[f"{col} :: std"] = np.nanstd(vals, ddof=1) if np.sum(~np.isnan(vals)) > 1 else np.nan
            row[f"{col} :: min"] = np.nanmin(vals) if np.any(~np.isnan(vals)) else np.nan
            row[f"{col} :: max"] = np.nanmax(vals) if np.any(~np.isnan(vals)) else np.nan
            row[f"{col} :: trend"] = LinearTrend(vals)
        for col in CUMULATIVE_STATE_COLS:
            if col in g.columns:
                row[col] = pd.to_numeric(g[col], errors="coerce").iloc[-1]
        rows.append(row)

    df = pd.DataFrame(rows)
    feature_cols = [c for c in df.columns if c != "StudentId"]
    print(f"  Built {len(feature_cols)} functional features for {len(df)} students "
          f"(vs. ~19 in the earlier snapshot design).")
    return df, feature_cols


def MakeModels():
    return {
        "RandomForest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            # depth/leaf settings match what the earlier nested-CV search found worked best across
            # constructs (modal max_depth=4, min_samples_leaf=10) -- reusing that finding rather than
            # re-tuning from scratch here.
            ("model", RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=10,
                                             random_state=RANDOM_STATE)),
        ]),
        "ElasticNet": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", ElasticNetCV(cv=3, random_state=RANDOM_STATE, max_iter=100000, tol=1e-3)),
        ]),
        "SVR_RBF": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", SVR(kernel="rbf", C=1.0, gamma="scale")),
        ]),
        "GradientBoosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.1,
                                                 random_state=RANDOM_STATE)),
        ]),
    }


def EvaluateOne(pipe, X, y, cv):
    pred = cross_val_predict(pipe, X, y, cv=cv)
    r2 = r2_score(y, pred)
    corr = pearsonr(y, pred)[0] if np.std(pred) > 0 else np.nan
    return r2, corr


def main():
    targets = LoadTargets()
    trace = LoadTraceWithDeltaDays()
    snapshot, feature_cols = AggregateFeatureFunctionals(trace, CUTOFF_DAYS)

    rows = []
    for construct in CONSTRUCTS:
        data = snapshot.merge(targets[construct], on="StudentId", how="inner")
        for target_name, target_col in TARGET_COLS.items():
            d = data.dropna(subset=[target_col]).copy()
            X = d[feature_cols].apply(pd.to_numeric, errors="coerce")
            y = d[target_col].astype(float)
            n = len(d)
            print(f"\n#### {construct} {target_name}: n={n} ####")
            if n < MIN_USABLE_N:
                print(f"  Fewer than {MIN_USABLE_N} usable students -- skipping.")
                continue

            n_folds = min(N_FOLDS, n)
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

            dummy_r2, dummy_corr = EvaluateOne(
                Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("model", DummyRegressor(strategy="mean"))]),
                X, y, cv,
            )

            for model_name, pipe in MakeModels().items():
                r2, corr = EvaluateOne(pipe, X, y, cv)
                beats = "BEATS baseline" if r2 > dummy_r2 else ""
                print(f"  {model_name:16s} R^2={r2:+.3f} (mean-baseline {dummy_r2:+.3f})  "
                      f"corr={corr:+.3f}  {beats}")
                rows.append({
                    "construct": construct, "target": target_name, "model": model_name, "n": n,
                    "cv_r2": r2, "cv_corr": corr, "dummy_cv_r2": dummy_r2, "dummy_cv_corr": dummy_corr,
                })

    results_df = pd.DataFrame(rows)
    results_df.to_csv("results/rq3_functional_features_multimodel_results.csv", index=False)
    print("\nWrote results/rq3_functional_features_multimodel_results.csv")

    print("\nDone. For each construct/target, compare every model's R^2 against that row's own "
          "mean-baseline (same CV folds, so it's a fair comparison). If NONE of the four models beats "
          "the mean-baseline for a given construct/target, that's now checked against a richer "
          "feature representation (functionals over the whole session history, not a single-session "
          "snapshot) AND four models with different inductive biases -- real grounds to call it a "
          "negative finding rather than a modeling artifact. If ElasticNet (the hardest to overfit) "
          "shows the same weak pattern RandomForest did for a specific construct/target, that's more "
          "convincing evidence of a real (if weak) relationship than RandomForest showing it alone.")


if __name__ == "__main__":
    main()
