"""rq3_predict_baseline_configuration_from_early_trace_rf.py

RQ3, first pass (2026-09-19): can a student's BASELINE motivational configuration -- their position,
at the start of the course, across self-efficacy and the three achievement-goal-orientation
dimensions (MAP/PAP/PAV) -- be predicted from behavioral trace data collected from the tutoring
system, WITHOUT using the survey at all? "Configuration" (not "profile" or "cluster") on purpose --
per the 2026-09-18 terminology note, this is the continuous, joint, multidimensional quantity, not a
discrete class, so the targets below are each construct's raw summed baseline score (continuous), not
a cluster label.

This needs pandas/scikit-learn -- both are NOT available in the cloud sandbox this session with the
real ~183MB trace file (only synthetic/tiny test copies exist there; the real file only exists on
this machine, in this same folder), so this is written to be run HERE, on this machine, the same way
the R growth-curve scripts already are. Everything it needs should already be sitting alongside it in
this LAK_2027_paper folder, except the survey file (see SURVEY_XLSX below).

## Design

- **Target**: each construct's raw baseline (first-observed) survey score -- SAME baseline
  definition already used for RQ1/RQ2 (`LoadRawBaseline`-style: sort by EndTime, first row per
  student). Continuous regression target, not a cluster/class.
- **Features**: for each student, the single most recent tutoring SESSION whose `Session End Time`
  falls strictly BEFORE that student's own baseline survey `EndTime` -- i.e. their trace-data state
  right before they took the baseline survey. That session's own feature row already includes this
  project's established cumulative "so far" features (unique KCs/units seen so far, etc. -- see
  `generate_session_level_features.py`), so no further cross-session aggregation is needed. This
  reuses the same feature block `predict_latent_cluster_from_session_data_so_far.py` already uses
  (`Delay Session Start Time (sec)` through `Num Unique Units So Far`), plus one new feature,
  `NPreBaselineSessions` (how many sessions that student had logged before taking the baseline
  survey at all).
- **Model**: a single RandomForestRegressor per construct (that's the "basic" ask), evaluated with
  K-fold cross-validation -- NOT in-sample R^2, since this is a prediction/generalization question,
  not an inferential hypothesis test (see this project's own RQ3-design notes) -- and compared
  against a "just predict the sample mean" DummyRegressor baseline, since R^2 alone can look
  deceptively reasonable even when a model adds nothing. A joint multi-output version (all 4
  constructs predicted by one RandomForestRegressor, matching the joint-modeling approach RQ1/RQ2
  ended up using) is also reported, since "configuration" is explicitly a JOINT position across the
  four dimensions, not four independent things.

## A real feasibility question this script answers, not assumes

Baseline surveys are often given very early in a course -- possibly before a student has logged much
(or any) tutor usage. If most students have zero sessions before their baseline survey, there's no
trace data to predict FROM, and this design can't work no matter what model is thrown at it. The
script prints exactly how many students have any pre-baseline trace data at all, up front, before
fitting anything. If that number is small, the honest fallback (not attempted here, flagging it for a
follow-up script) is to instead predict the TRAJECTORY (growth-curve slope) from a fixed early-days
window of trace data -- that target doesn't have this same "before a specific instant" constraint,
since a slope is estimated from the whole semester and any early window of trace data logically
precedes most of it.

## Output

`rq3_baseline_config_rf_per_construct_results.csv` (CV R^2/MAE vs. the mean-baseline, per construct),
`rq3_baseline_config_rf_feature_importances_<construct>.csv` (top features, descriptive, from a
full-data refit -- not a CV result), `rq3_baseline_config_rf_joint_results.csv` (the joint
multi-output version's per-construct R^2).
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline

np.random.seed(42)

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}

# All of these are expected to already sit alongside this script in LAK_2027_paper, matching every
# other script in this project's run pattern -- except the survey file, which lives in the sibling
# "From Leigh" folder. Adjust SURVEY_XLSX if your local folder layout differs; it just needs to
# resolve to LongitudinalSummedAGQRDatabyUnit.xlsx.
# 2026-09-19: switched to the step-count-fixed file (see compute_corrected_step_count_by_session.py /
# swap_step_count_into_session_features.py) -- "Step Count Session" was a constant in the original
# file due to a session_df.shape[1] vs shape[0] bug in generate_session_level_features.py, so it
# carried zero information (among the CORE_FEATURE_COLS below) in every prior RQ3 run.
TRACE_CSV = "data/processed/session_level_step_data_step_count_fixed.csv"
ID_MAP_CSV = "data/processed/student_id_session_map.csv"
SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"

N_FOLDS = 5
N_ESTIMATORS = 500
RANDOM_STATE = 42
MIN_USABLE_N = 20  # below this, a CV R^2 estimate isn't trustworthy enough to report

# Brandon's real 2026-09-19 run showed the full feature set (per-KC and per-unit "so far" dummy
# columns) is ~16,840 columns against only ~100-300 usable students -- hopelessly underdetermined for
# any model at that ratio, tuned or not, and very likely why RandomForest underperformed the
# predict-the-mean baseline. Defaulting to the much smaller, well-populated core set; flip this back
# to False for a wider run only after the core set has been tried.
USE_CORE_FEATURES_ONLY = True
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


def LoadBaselineSurveyAndTimestamp():
    """Each student's first (earliest EndTime) survey row -- same baseline definition as
    `LoadRawBaseline` elsewhere in this project -- but this version also keeps the baseline EndTime
    itself, since that's what we need to cut trace data off at (the leakage guard)."""
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    for col in RAW_SCORE_COLS.values():
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EndTime"] = pd.to_datetime(df["EndTime"], errors="coerce")
    df = df.dropna(subset=["EndTime"]).copy()
    df = df.sort_values(["StudentId", "EndTime"])
    baseline = df.groupby("StudentId", as_index=False).first()
    keep_cols = ["StudentId", "EndTime"] + list(RAW_SCORE_COLS.values())
    baseline = baseline[keep_cols].rename(columns={"EndTime": "BaselineEndTime"})
    return baseline


def LoadTraceSnapshotBeforeBaseline(baseline):
    """Loads the raw per-session behavioral feature file. Its own student-id column is literally
    named 'Student Id' but is in the Anon-Student-Id namespace (confirmed against
    join_session_level_step_data_with_surveys.py, which does the same rename) -- NOT the same
    namespace the survey file's 'StudentId' column uses. Routes through student_id_session_map.csv
    to reconcile the two before matching against the survey baseline."""
    trace = pd.read_csv(TRACE_CSV, low_memory=False)
    trace = trace.rename(columns={"Student Id": "Anon Student Id"})
    trace["Session End Time"] = pd.to_datetime(trace["Session End Time"], errors="coerce")
    trace = trace.dropna(subset=["Session End Time", "Anon Student Id"])

    id_map = pd.read_csv(ID_MAP_CSV)  # columns: Anon Student Id, Session Id
    trace = trace.merge(id_map, on="Anon Student Id", how="inner")
    trace = trace.rename(columns={"Session Id": "StudentId"})  # now matches survey's StudentId

    merged = trace.merge(baseline[["StudentId", "BaselineEndTime"]], on="StudentId", how="inner")
    n_with_baseline = merged["StudentId"].nunique()

    before = merged[merged["Session End Time"] < merged["BaselineEndTime"]].copy()
    n_with_pre_baseline = before["StudentId"].nunique()

    print(f"Students with a baseline survey AND at least one trace session matched by id: {n_with_baseline}")
    print(f"...of those, students with >=1 session strictly BEFORE their baseline survey: "
          f"{n_with_pre_baseline} ({100 * n_with_pre_baseline / max(n_with_baseline, 1):.1f}%)")
    if n_with_pre_baseline < MIN_USABLE_N:
        print(f"WARNING: fewer than {MIN_USABLE_N} students have any pre-baseline trace data. "
              "Baseline-configuration prediction from trace data may not be feasible at this sample "
              "size -- see this script's header for the trajectory-based fallback design.")

    n_sessions_before = before.groupby("StudentId").size().rename("NPreBaselineSessions")
    before = before.sort_values(["StudentId", "Session End Time"])
    last_session = before.groupby("StudentId", as_index=False).last()
    last_session = last_session.merge(n_sessions_before, on="StudentId", how="left")
    return last_session


def GetFeatureColumns(df):
    if USE_CORE_FEATURES_ONLY:
        feats = [c for c in CORE_FEATURE_COLS if c in df.columns]
    else:
        start_col, end_col = "Delay Session Start Time (sec)", "Num Unique Units So Far"
        if start_col not in df.columns or end_col not in df.columns:
            raise ValueError(
                f"Expected boundary columns '{start_col}' / '{end_col}' not found in trace data -- "
                f"got columns starting with: {df.columns.tolist()[:15]}"
            )
        start_idx, end_idx = df.columns.get_loc(start_col), df.columns.get_loc(end_col)
        feats = df.columns[start_idx:end_idx + 1].tolist()
    feats = feats + ["NPreBaselineSessions"]
    return [f for f in feats if f in df.columns]


def BuildDataset():
    baseline = LoadBaselineSurveyAndTimestamp()
    trace_snapshot = LoadTraceSnapshotBeforeBaseline(baseline)
    data = trace_snapshot.merge(baseline, on="StudentId", how="inner")
    feature_cols = GetFeatureColumns(data)
    return data, feature_cols


def MakeModels():
    rf_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)),
    ])
    dummy_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("dummy", DummyRegressor(strategy="mean")),
    ])
    return rf_pipe, dummy_pipe


def EvaluateConstruct(data, feature_cols, construct):
    y_col = RAW_SCORE_COLS[construct]
    d = data.dropna(subset=[y_col]).copy()
    X = d[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = d[y_col].astype(float)
    n = len(d)

    print(f"\n#### {construct}: n={n} students with usable pre-baseline trace + baseline score ####")
    if n < MIN_USABLE_N:
        print(f"  Fewer than {MIN_USABLE_N} usable students -- skipping (not a trustworthy CV estimate).")
        return None

    n_folds = min(N_FOLDS, n)
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    rf_pipe, dummy_pipe = MakeModels()

    rf_pred = cross_val_predict(rf_pipe, X, y, cv=cv)
    dummy_pred = cross_val_predict(dummy_pipe, X, y, cv=cv)

    rf_r2, dummy_r2 = r2_score(y, rf_pred), r2_score(y, dummy_pred)
    rf_mae, dummy_mae = mean_absolute_error(y, rf_pred), mean_absolute_error(y, dummy_pred)

    print(f"  Cross-validated R^2  -- RandomForest: {rf_r2:.4f}   predict-the-mean baseline: {dummy_r2:.4f}")
    print(f"  Cross-validated MAE  -- RandomForest: {rf_mae:.4f}   predict-the-mean baseline: {dummy_mae:.4f}")
    if rf_r2 <= dummy_r2:
        print("  RandomForest does NOT beat predicting the sample mean for this construct, at this "
              "sample size / feature set -- a real (negative) finding, not a bug.")

    rf_pipe.fit(X, y)  # full-data refit, for descriptive feature importances only (not a CV result)
    # SimpleImputer silently DROPS any column that is entirely NaN in the fit data (keep_empty_
    # features=False is the default), so the fitted RF can end up with fewer columns than
    # len(feature_cols) -- that mismatch is exactly what crashed this line on Brandon's real run
    # (9650 kept vs. 16840 requested.) Read back which columns the imputer actually kept instead of
    # assuming a 1:1 match.
    try:
        kept_features = rf_pipe.named_steps["impute"].get_feature_names_out(feature_cols)
    except Exception:
        kept_features = feature_cols[: len(rf_pipe.named_steps["rf"].feature_importances_)]
    importances = pd.Series(rf_pipe.named_steps["rf"].feature_importances_, index=kept_features)
    importances = importances.sort_values(ascending=False)
    print("  Top 15 features by importance (full-data refit, descriptive only):")
    print(importances.head(15).to_string())

    return {
        "construct": construct, "n": n, "n_folds": n_folds,
        "rf_cv_r2": rf_r2, "dummy_cv_r2": dummy_r2,
        "rf_cv_mae": rf_mae, "dummy_cv_mae": dummy_mae,
        "importances": importances,
    }


def EvaluateJoint(data, feature_cols):
    y_cols = list(RAW_SCORE_COLS.values())
    d = data.dropna(subset=y_cols).copy()
    X = d[feature_cols].apply(pd.to_numeric, errors="coerce")
    Y = d[y_cols].astype(float)
    n = len(d)

    print(f"\n#### Joint (all 4 constructs, students with ALL 4 baseline scores): n={n} ####")
    if n < MIN_USABLE_N:
        print(f"  Fewer than {MIN_USABLE_N} usable students -- skipping joint model.")
        return None

    n_folds = min(N_FOLDS, n)
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    rf_pipe, dummy_pipe = MakeModels()

    rf_pred = cross_val_predict(rf_pipe, X, Y, cv=cv)
    dummy_pred = cross_val_predict(dummy_pipe, X, Y, cv=cv)

    rows = []
    for i, construct in enumerate(CONSTRUCTS):
        r2 = r2_score(Y.iloc[:, i], rf_pred[:, i])
        dummy_r2 = r2_score(Y.iloc[:, i], dummy_pred[:, i])
        print(f"  {construct}: joint-model CV R^2={r2:.4f} (predict-the-mean: {dummy_r2:.4f})")
        rows.append({"construct": construct, "joint_rf_cv_r2": r2, "joint_dummy_cv_r2": dummy_r2, "n": n})
    return pd.DataFrame(rows)


def main():
    data, feature_cols = BuildDataset()
    print(f"\nUsing {len(feature_cols)} features "
          f"({'core session-level aggregates only' if USE_CORE_FEATURES_ONLY else 'full feature set, matching predict_latent_cluster_from_session_data_so_far.py'}).")

    summary_rows = []
    for construct in CONSTRUCTS:
        result = EvaluateConstruct(data, feature_cols, construct)
        if result is None:
            continue
        result["importances"].rename("importance").to_csv(
            f"results/rq3_baseline_config_rf_feature_importances_{construct}.csv", header=True
        )
        summary_rows.append({k: v for k, v in result.items() if k != "importances"})

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv("results/rq3_baseline_config_rf_per_construct_results.csv", index=False)
        print("\nWrote results/rq3_baseline_config_rf_per_construct_results.csv")
    else:
        print("\nNo construct had enough usable data to evaluate.")

    joint_df = EvaluateJoint(data, feature_cols)
    if joint_df is not None:
        joint_df.to_csv("results/rq3_baseline_config_rf_joint_results.csv", index=False)
        print("\nWrote results/rq3_baseline_config_rf_joint_results.csv")

    print("\nDone. Read each construct's RandomForest CV R^2 against its own predict-the-mean "
          "baseline first, not against zero -- beating the mean-baseline is the real bar. If nothing "
          "clears it, that's a legitimate RQ3 finding (this early-trace feature set doesn't recover "
          "baseline configuration at this sample size), not a failed run.")


if __name__ == "__main__":
    main()
