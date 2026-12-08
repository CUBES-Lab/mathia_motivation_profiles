"""rq3_predict_configuration_and_trajectory_from_trace_so_far_rf.py

RQ3, second design (2026-09-19) -- replaces the timing assumption in
`rq3_predict_baseline_configuration_from_early_trace_rf.py`. That first version required trace data
to fall strictly before each student's baseline SURVEY timestamp -- Brandon's objection was that the
baseline survey may have been given very early in the course, before most students had logged much
(or any) tutor activity, which could leave too little pre-survey trace data to predict from at all.

This version doesn't need to align to survey-administration timing at all. Per Brandon's 2026-09-19
reframing, it splits RQ3 into two pieces:

  (1) Using ALL of a student's trace data (the whole semester), can we predict their motivational
      configuration and trajectory at all? (Establishes whether there's any signal before asking
      about timing.)
  (2) How EARLY in the course can we still do this -- i.e., how does prediction accuracy change as we
      use less and less trace data, moving backward from "the whole semester" toward "just the first
      few days"?

Both are answered by one run: predict each construct's motivational configuration (operationalized as
the growth-curve model's RandomIntercept_z -- already shown to correlate r=.84-.94 with the literal
first-survey baseline score, see rq2-baseline-vs-trajectory-incremental-value-findings.md) and
motivational trajectory (RandomSlope_z) from a snapshot of trace features "as of" a given number of
days into THAT STUDENT'S OWN tutor usage (DeltaDays, measured from their own first logged session --
same definition already used in predict_latent_cluster_from_session_data_so_far.py, reused here for
continuity), swept across a range of day-cutoffs from short to "no limit" (=piece 1). This is
identical in spirit to that existing script's day-cutoff ablations, just with a continuous regression
target (RandomForestRegressor) instead of a discrete cluster-membership target
(RandomForestClassifier).

## Deliberately still "basic," per Brandon's 2026-09-19 call

No hyperparameter tuning yet (plain RandomForestRegressor with generic settings) -- just plain K-fold
CV against a predict-the-mean DummyRegressor baseline, at each day-cutoff. The plan is: see whether
this curve shows any real signal first; only if it does, come back and add nested CV with an actual
hyperparameter search (needed once tuning is introduced, so the reported score isn't optimistic from
using the same folds to both pick settings and grade them) -- not needed for this untuned pass.

## Needs to run on Brandon's machine

Same as the previous RQ3 script -- the ~183MB `session_level_step_data.csv` only exists here, not in
the cloud sandbox. Needs pandas/scikit-learn (already used successfully elsewhere in this project) and
optionally matplotlib for the summary plot (skipped gracefully if not installed).

## Output

`rq3_early_detection_curve_results.csv` -- one row per (day-cutoff x construct x target-type), with n,
cross-validated R^2, cross-validated Pearson correlation, and the same two metrics for the
predict-the-mean baseline, for both RandomForestRegressor and the baseline. This is the raw data
behind "how does accuracy change as we use less data" -- plot `cutoff_days` (x) against `rf_cv_r2` or
`rf_cv_corr` (y), one line per construct x target-type, to see the curve. If matplotlib is available,
`rq3_early_detection_curve.png` is also written directly.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_predict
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

# Same ablation values already used for the discrete-cluster version of this "so far" design in
# predict_latent_cluster_from_session_data_so_far.py, plus a large value standing in for "no limit /
# use this student's entire observed history" -- piece (1) of Brandon's split is just this last one.
DAY_CUTOFFS = [5, 13, 25, 50, 100000]

N_FOLDS = 5
N_ESTIMATORS = 500
RANDOM_STATE = 42
MIN_USABLE_N = 20  # below this, a CV estimate isn't trustworthy enough to report

# Brandon's real 2026-09-19 run of the earlier RQ3 script showed the full feature set (per-KC and
# per-unit "so far" dummy columns) is ~16,840 columns against only ~100-300 usable students --
# hopelessly underdetermined for any model at that ratio, tuned or not, and the likely reason
# RandomForest underperformed the predict-the-mean baseline there. Defaulting to the much smaller,
# consistently-populated core session-level aggregates here for the same reason; set to False for a
# wider run only once the core set has been tried and, if it shows nothing, deliberately ruled out.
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


def LoadTargets():
    """Each construct's growth-curve BLUPs -- already z-scored, already keyed on StudentId (the
    Session-Id namespace, same as the survey file), already sitting in this folder from the RQ1/RQ2
    work. No new modeling -- just reusing them as regression targets."""
    targets = {}
    for construct in CONSTRUCTS:
        df = pd.read_csv(BLUP_CSV_TEMPLATE % construct)
        df = df[["StudentId", "RandomIntercept_z", "RandomSlope_z"]].dropna()
        targets[construct] = df
    return targets


def LoadTraceWithDeltaDays():
    """Loads the raw per-session behavioral feature file. Its own id column is literally named
    'Student Id' but is in the Anon-Student-Id namespace (confirmed against
    join_session_level_step_data_with_surveys.py, which does the same rename) -- reconciled to the
    survey/BLUP files' StudentId (Session-Id namespace) via student_id_session_map.csv. DeltaDays is
    each session's distance, in days, from THAT STUDENT'S OWN first logged session -- not from any
    calendar date or survey timestamp, so there's no timing-alignment question left to get wrong."""
    trace = pd.read_csv(TRACE_CSV, low_memory=False)
    trace = trace.rename(columns={"Student Id": "Anon Student Id"})
    trace["Session End Time"] = pd.to_datetime(trace["Session End Time"], errors="coerce")
    trace = trace.dropna(subset=["Session End Time", "Anon Student Id"])

    id_map = pd.read_csv(ID_MAP_CSV)  # columns: Anon Student Id, Session Id
    trace = trace.merge(id_map, on="Anon Student Id", how="inner")
    trace = trace.rename(columns={"Session Id": "StudentId"})  # now matches BLUP files' StudentId

    trace = trace.sort_values(["StudentId", "Session End Time"])
    first_time = trace.groupby("StudentId")["Session End Time"].transform("min")
    trace["DeltaDays"] = (trace["Session End Time"] - first_time).dt.total_seconds() / 86400.0

    n_students = trace["StudentId"].nunique()
    max_days = trace.groupby("StudentId")["DeltaDays"].max()
    print(f"Students with trace data reconciled to a Session Id: {n_students}")
    print(f"Distribution of each student's own observed span (days from their first to last "
          f"session): min={max_days.min():.1f}, median={max_days.median():.1f}, max={max_days.max():.1f}")
    return trace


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
    feats = feats + ["NSessionsSoFar"]
    return [f for f in feats if f in df.columns]


def SnapshotAsOfCutoff(trace, cutoff_days):
    """For each student, their most recent session with DeltaDays <= cutoff_days -- i.e., their trace
    state 'as of' that many days into their own tutor usage. A cutoff of 100000 is effectively no
    limit (piece 1 of Brandon's split: use everything)."""
    within = trace[trace["DeltaDays"] <= cutoff_days].copy()
    n_sessions_so_far = within.groupby("StudentId").size().rename("NSessionsSoFar")
    within = within.sort_values(["StudentId", "Session End Time"])
    snapshot = within.groupby("StudentId", as_index=False).last()
    snapshot = snapshot.merge(n_sessions_so_far, on="StudentId", how="left")
    return snapshot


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


def EvaluateOne(data, feature_cols, target_col):
    d = data.dropna(subset=[target_col]).copy()
    X = d[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = d[target_col].astype(float)
    n = len(d)
    if n < MIN_USABLE_N:
        return {"n": n, "usable": False}

    n_folds = min(N_FOLDS, n)
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    rf_pipe, dummy_pipe = MakeModels()

    rf_pred = cross_val_predict(rf_pipe, X, y, cv=cv)
    dummy_pred = cross_val_predict(dummy_pipe, X, y, cv=cv)

    rf_r2, dummy_r2 = r2_score(y, rf_pred), r2_score(y, dummy_pred)
    rf_corr = pearsonr(y, rf_pred)[0] if np.std(rf_pred) > 0 else np.nan
    dummy_corr = pearsonr(y, dummy_pred)[0] if np.std(dummy_pred) > 0 else np.nan

    return {
        "n": n, "usable": True, "n_folds": n_folds,
        "rf_cv_r2": rf_r2, "dummy_cv_r2": dummy_r2,
        "rf_cv_corr": rf_corr, "dummy_cv_corr": dummy_corr,
    }


def main():
    targets = LoadTargets()
    trace = LoadTraceWithDeltaDays()
    print(f"\nFeature set: {'core session-level aggregates only' if USE_CORE_FEATURES_ONLY else 'full feature set (per-KC/per-unit columns included)'}.")

    rows = []
    for cutoff in DAY_CUTOFFS:
        label = "all data (no limit)" if cutoff >= 100000 else f"first {cutoff} days"
        print(f"\n==== Cutoff: {label} ====")
        snapshot = SnapshotAsOfCutoff(trace, cutoff)
        feature_cols = GetFeatureColumns(snapshot)
        print(f"  Students with a trace snapshot at this cutoff: {snapshot['StudentId'].nunique()}")

        for construct in CONSTRUCTS:
            data = snapshot.merge(targets[construct], on="StudentId", how="inner")
            for target_name, target_col in TARGET_COLS.items():
                result = EvaluateOne(data, feature_cols, target_col)
                result.update({
                    "cutoff_days": cutoff, "cutoff_label": label,
                    "construct": construct, "target": target_name,
                })
                rows.append(result)
                if result["usable"]:
                    print(f"  {construct:8s} {target_name:14s} n={result['n']:3d}  "
                          f"RF R^2={result['rf_cv_r2']:+.3f} (mean-baseline {result['dummy_cv_r2']:+.3f})  "
                          f"RF corr={result['rf_cv_corr']:+.3f}")
                else:
                    print(f"  {construct:8s} {target_name:14s} n={result['n']:3d}  "
                          f"-- fewer than {MIN_USABLE_N}, skipped")

    results_df = pd.DataFrame(rows)
    results_df.to_csv("results/rq3_early_detection_curve_results.csv", index=False)
    print("\nWrote results/rq3_early_detection_curve_results.csv")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
        for ax, construct in zip(axes.flat, CONSTRUCTS):
            sub = results_df[(results_df["construct"] == construct) & results_df["usable"]]
            for target_name in TARGET_COLS:
                s = sub[sub["target"] == target_name].sort_values("cutoff_days")
                ax.plot(s["cutoff_days"], s["rf_cv_r2"], marker="o", label=target_name)
            ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
            ax.set_xscale("log")
            ax.set_title(construct)
            ax.set_xlabel("Days of trace data used (log scale)")
            ax.set_ylabel("Cross-validated R^2")
        axes.flat[0].legend()
        fig.suptitle("RQ3 early-detection curve: RandomForest CV R^2 vs. amount of trace data used")
        fig.tight_layout()
        fig.savefig("results/rq3_early_detection_curve.png", dpi=150)
        print("Wrote results/rq3_early_detection_curve.png")
    except ImportError:
        print("matplotlib not available -- skipped the plot; the CSV has everything needed to make one.")

    print("\nDone. Read rf_cv_r2 (and rf_cv_corr) against dummy_cv_r2/dummy_cv_corr at each cutoff, "
          "not against zero. The 'all data (no limit)' row for each construct/target answers "
          "Brandon's piece (1) -- is there any signal at all. The full row-by-cutoff sweep answers "
          "piece (2) -- how early can we still detect it, and how much does accuracy degrade moving "
          "backward toward less data.")


if __name__ == "__main__":
    main()
