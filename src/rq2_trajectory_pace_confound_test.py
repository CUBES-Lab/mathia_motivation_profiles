"""rq2_trajectory_pace_confound_test.py

Follow-up to rq2_joint_multidim_baseline_vs_trajectory_grade_test.py, prompted by a coauthor's
question (2026-09-23 email) about whether the growth-curve trajectory (RandomSlope_z) is confounded
with how quickly a student progressed through the course. The growth-curve model regresses each
construct's raw score on delta_days, the number of calendar days since that student's own first
observed survey, not on occasion number. Since surveys are administered between instructional units,
a student who moves through units faster accumulates the same number of occasions in fewer calendar
days. The concern: two students with identical raw-score sequences but different pacing would get
different slope (trajectory) estimates purely from pacing, and if pacing itself predicts grade, part
of RQ2's headline incremental-value result (Model BT beats Model BO, p=.042) could be pace rather than
motivational change.

This script:
  1. Builds a per-student pace variable from the same eligibility window used to fit the growth-curve
     models (delta_days in [0, 50], at least 3 occasions, max observed day >= 5 -- see
     fit_sumscore_growth_params_hierarchical_clusters.R). Pace is defined as
     (days elapsed) / (number of distinct instructional units observed) -- i.e., average calendar
     days per unit. Note: in this dataset every survey occasion maps to a distinct Unit value, so this
     is numerically identical to the average calendar-day gap between consecutive survey occasions;
     there is only one pace measure to construct here, not two independent ones.
  2. Attaches that pace variable to the exact N=228 joint-model sample used by
     rq2_joint_multidim_baseline_vs_trajectory_grade_test.py (raw-first-survey baseline, per the
     2026-09-23 correction -- NOT RandomIntercept_z; see that script and the corresponding Methods-text
     fix), and checks:
       (a) does pace correlate with each construct's RandomSlope_z (trajectory)?
       (b) does pace correlate with FinalMath (grade)?
       (c) does trajectory's incremental value beyond baseline survive once pace is added as a
           covariate to both the baseline-only and baseline+trajectory models?

Input files (same as rq2_joint_multidim_baseline_vs_trajectory_grade_test.py, plus the raw trajectory
export for pace):
  - data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx
  - data/processed/growth_mixture_hierarchical_sumscore_blups_<construct>.csv (one per construct)
  - data/processed/sumscore_survey_trajectories_by_day.csv

Output: results/rq2_trajectory_pace_confound_test_results.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
RAW_TRAJECTORIES_CSV = "data/processed/sumscore_survey_trajectories_by_day.csv"
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
OUT_CSV = "results/rq2_trajectory_pace_confound_test_results.csv"

# Same eligibility window as fit_sumscore_growth_params_hierarchical_clusters.R
DELTA_DAY_THRESHOLD_MIN = 5
DELTA_DAY_THRESHOLD_MAX = 50
MIN_OBS_PER_STUDENT = 3


def BuildPaceVariable():
    """Per-student pace = calendar days elapsed / distinct instructional units observed, computed
    over the same eligibility window the growth-curve models use (pooled across constructs, matching
    fit_sumscore_growth_params_hierarchical_clusters.R's `eligible_students` logic)."""
    raw = pd.read_csv(RAW_TRAJECTORIES_CSV)
    raw["StudentId"] = raw["StudentId"].astype(str)
    raw = raw[(raw["delta_days"] >= 0) & (raw["delta_days"] <= DELTA_DAY_THRESHOLD_MAX)].copy()

    summary = raw.groupby("StudentId").agg(
        max_day=("delta_days", "max"), n_obs=("delta_days", "size")
    ).reset_index()
    eligible = summary[
        (summary["max_day"] >= DELTA_DAY_THRESHOLD_MIN) & (summary["n_obs"] >= MIN_OBS_PER_STUDENT)
    ]["StudentId"]

    raw_elig = raw[raw["StudentId"].isin(eligible)]
    units = raw_elig.dropna(subset=["Unit"]).groupby("StudentId")["Unit"].nunique().rename("n_units")

    pace_df = summary[summary["StudentId"].isin(eligible)].merge(units, on="StudentId", how="left")
    pace_df["n_units"] = pace_df["n_units"].fillna(0)
    pace_df["days_per_unit"] = pace_df["max_day"] / pace_df["n_units"].replace(0, np.nan)
    return pace_df[["StudentId", "max_day", "n_obs", "n_units", "days_per_unit"]]


def LoadRawBaseline(construct):
    """Each student's raw score at their first observed survey occasion (the corrected baseline
    definition, 2026-09-23 -- NOT the growth-curve RandomIntercept_z)."""
    col = RAW_SCORE_COLS[construct]
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EndTime"] = pd.to_datetime(df["EndTime"], errors="coerce")
    df = df.dropna(subset=[col, "EndTime"]).copy()
    df = df.sort_values(["StudentId", "EndTime"])
    baseline = df.groupby("StudentId", as_index=False).first()
    return baseline[["StudentId", col]].rename(columns={col: f"Baseline_{construct}"})


def ZScore(s):
    return (s - s.mean()) / s.std(ddof=1)


def BuildJointDatasetWithPace():
    merged = None
    final_math_cols = []
    for construct in CONSTRUCTS:
        baseline_df = LoadRawBaseline(construct)
        blup_df = pd.read_csv(BLUP_CSV_TEMPLATE % construct, dtype={"StudentId": str})
        blup_df = blup_df.rename(columns={
            "RandomSlope_z": f"Slope_{construct}",
            "RandomIntercept_z": f"Intercept_{construct}",
            "FinalMath": f"FinalMath_{construct}",
        })[["StudentId", f"Slope_{construct}", f"Intercept_{construct}", f"FinalMath_{construct}"]]
        final_math_cols.append(f"FinalMath_{construct}")

        combined = baseline_df.merge(blup_df, on="StudentId", how="inner")
        merged = combined if merged is None else merged.merge(combined, on="StudentId", how="inner")

    pace_df = BuildPaceVariable()[["StudentId", "days_per_unit"]].dropna()
    merged = merged.merge(pace_df, on="StudentId", how="inner")
    merged = merged.dropna().reset_index(drop=True)

    fm = merged[final_math_cols]
    max_spread = (fm.max(axis=1) - fm.min(axis=1)).max()
    if max_spread > 1e-9:
        raise ValueError(f"FinalMath differs across construct files by up to {max_spread} -- investigate before proceeding.")
    merged["FinalMath"] = merged[final_math_cols[0]]
    merged = merged.drop(columns=final_math_cols)
    return merged


def main():
    df = BuildJointDatasetWithPace()
    n = len(df)
    print(f"Joint sample with pace attached: N={n}\n")

    baseline_cols, slope_cols = [], []
    for construct in CONSTRUCTS:
        bcol = f"Baseline_{construct}_z"
        df[bcol] = ZScore(df[f"Baseline_{construct}"])
        baseline_cols.append(bcol)
        slope_cols.append(f"Slope_{construct}")

    df["Pace_z"] = ZScore(df["days_per_unit"])
    y = df["FinalMath"].to_numpy(dtype=float)

    print("=== Correlations: pace (days per unit) vs trajectory (RandomSlope_z), per construct ===")
    slope_pace_corrs = {}
    for construct in CONSTRUCTS:
        r = df["Pace_z"].corr(df[f"Slope_{construct}"])
        slope_pace_corrs[construct] = r
        print(f"  {construct}: r = {r:.4f}")

    grade_pace_corr = df["Pace_z"].corr(df["FinalMath"])
    print(f"\n=== Correlation: pace vs FinalMath ===\n  r = {grade_pace_corr:.4f}")

    # Model A0: baseline only (the paper's current Model BO)
    Xa0 = sm.add_constant(df[baseline_cols].to_numpy(dtype=float))
    model_a0 = sm.OLS(y, Xa0).fit()

    # Model A: baseline + pace
    Xa = sm.add_constant(df[baseline_cols + ["Pace_z"]].to_numpy(dtype=float))
    model_a = sm.OLS(y, Xa).fit()

    # Model B: baseline + pace + trajectory (all 4 slopes)
    Xb = sm.add_constant(df[baseline_cols + ["Pace_z"] + slope_cols].to_numpy(dtype=float))
    model_b = sm.OLS(y, Xb).fit()

    ftest_pace = model_a.compare_f_test(model_a0)
    ftest_slopes = model_b.compare_f_test(model_a)

    print(f"\n=== Does pace alone add value beyond baseline? ===")
    print(f"Model (baseline only): R2={model_a0.rsquared:.4f}")
    print(f"Model (baseline+pace): R2={model_a.rsquared:.4f}, "
          f"incremental F({ftest_pace[2]:.0f},{int(model_a.df_resid)})={ftest_pace[0]:.4f}, "
          f"p={ftest_pace[1]:.5f}, pace beta={model_a.params[-1]:.4f}, pace p={model_a.pvalues[-1]:.4f}")

    print(f"\n=== Pace-adjusted RQ2 test: does trajectory add value beyond baseline+pace? ===")
    print(f"Model A' (baseline + pace): R2={model_a.rsquared:.4f}")
    print(f"Model B' (baseline + pace + trajectory): R2={model_b.rsquared:.4f}")
    print(f"Delta R2 (trajectory beyond baseline+pace) = {model_b.rsquared - model_a.rsquared:.4f}")
    print(f"Incremental F({ftest_slopes[2]:.0f},{int(model_b.df_resid)}) = {ftest_slopes[0]:.4f}, "
          f"p = {ftest_slopes[1]:.5f}")

    print("\n(For comparison, the paper's currently reported trajectory-beyond-baseline test, "
          "without pace as a covariate: F(4,219)=2.52, p=.042, "
          "from rq2_joint_multidim_baseline_vs_trajectory_grade_test.py)")

    results_df = pd.DataFrame([{
        "n": n,
        "slope_pace_corr_SelfEff": slope_pace_corrs["SelfEff"],
        "slope_pace_corr_MAP": slope_pace_corrs["MAP"],
        "slope_pace_corr_PAP": slope_pace_corrs["PAP"],
        "slope_pace_corr_PAV": slope_pace_corrs["PAV"],
        "grade_pace_corr": grade_pace_corr,
        "modelA0_r2_baseline_only": model_a0.rsquared,
        "modelA_r2_baseline_plus_pace": model_a.rsquared,
        "pace_incremental_F": ftest_pace[0],
        "pace_incremental_p": ftest_pace[1],
        "pace_beta": model_a.params[-1],
        "pace_p": model_a.pvalues[-1],
        "modelB_r2_baseline_pace_trajectory": model_b.rsquared,
        "trajectory_incremental_F_controlling_for_pace": ftest_slopes[0],
        "trajectory_incremental_p_controlling_for_pace": ftest_slopes[1],
        "trajectory_incremental_p_without_pace_control_for_comparison": 0.042304093337260096,
    }])
    results_df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
