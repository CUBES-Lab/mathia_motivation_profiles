"""detect_trajectory_crossover_students.py

Brandon's question (2026-09-18): does the growth-curve model support detecting students whose
trajectory "crosses over" -- i.e., starts on one side of the (classroom-adjusted) population-average
trajectory and ends up on the other side by the end of their observed data?

This requires no new modeling -- it's directly computable from the already-fit growth-curve BLUPs
(growth_mixture_hierarchical_sumscore_blups_<construct>.csv). The day-indexed model is
    y ~ delta_days * Classroom + (delta_days | subj)
with delta_days NOT centered (raw day count from the start of the data, confirmed directly against
fit_sumscore_growth_params_hierarchical_clusters.R). RandomIntercept/RandomSlope are therefore each
student's DEVIATION from their classroom's fixed (population-average) intercept and slope -- i.e.
        dev_i(t) = RandomIntercept_i + RandomSlope_i * t
is exactly how far above/below the classroom-average trajectory student i is predicted to be at day
t. A student "crosses over" if the sign of dev_i(t) flips somewhere within THEIR OWN observed day
range [first_day_i, last_day_i] for that construct -- i.e. the crossing point t* = -RandomIntercept_i
/ RandomSlope_i falls inside data actually observed for that student, not an extrapolation beyond it.

Two directions are distinguished:
  - "improver" crossover: starts below the classroom-average trajectory, ends above it.
  - "decliner" crossover: starts above the classroom-average trajectory, ends below it.
"""
import numpy as np
import pandas as pd

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
TRAJ_CSV = "data/processed/sumscore_survey_trajectories_by_day.csv"
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
OUT_CSV = "results/trajectory_crossover_students_results.csv"
OUT_SUMMARY_CSV = "results/trajectory_crossover_summary_by_construct.csv"


def GetObservedDayRange(construct):
    col = RAW_SCORE_COLS[construct]
    df = pd.read_csv(TRAJ_CSV, dtype={"StudentId": str})
    df = df.dropna(subset=[col, "delta_days"])
    day_range = df.groupby("StudentId")["delta_days"].agg(first_day="min", last_day="max", n_obs="count")
    return day_range.reset_index()


def DetectCrossovers(construct):
    day_range = GetObservedDayRange(construct)
    blup_df = pd.read_csv(BLUP_CSV_TEMPLATE % construct, dtype={"StudentId": str})
    df = blup_df.merge(day_range, on="StudentId", how="inner")
    df = df.dropna(subset=["RandomIntercept", "RandomSlope", "first_day", "last_day"])
    df = df[df["n_obs"] >= 3].copy()  # need at least 3 observations for a slope estimate to mean much

    def dev(row, t):
        return row["RandomIntercept"] + row["RandomSlope"] * t

    df["dev_first"] = df.apply(lambda r: dev(r, r["first_day"]), axis=1)
    df["dev_last"] = df.apply(lambda r: dev(r, r["last_day"]), axis=1)
    df["crosses"] = np.sign(df["dev_first"]) != np.sign(df["dev_last"])
    # guard against the (rare) exact-zero edge case counting as a spurious crossover
    df.loc[(df["dev_first"] == 0) | (df["dev_last"] == 0), "crosses"] = False

    df["crossing_day"] = np.where(
        df["RandomSlope"] != 0, -df["RandomIntercept"] / df["RandomSlope"], np.nan
    )
    df["direction"] = np.select(
        [df["crosses"] & (df["dev_first"] < 0) & (df["dev_last"] > 0),
         df["crosses"] & (df["dev_first"] > 0) & (df["dev_last"] < 0)],
        ["improver", "decliner"],
        default="none",
    )
    df["construct"] = construct
    return df[["construct", "StudentId", "Classroom", "first_day", "last_day", "n_obs",
               "RandomIntercept", "RandomSlope", "dev_first", "dev_last",
               "crosses", "crossing_day", "direction", "FinalMath"]]


def main():
    all_rows = []
    summary_rows = []
    for construct in CONSTRUCTS:
        df = DetectCrossovers(construct)
        all_rows.append(df)

        n_total = len(df)
        n_cross = int(df["crosses"].sum())
        n_improver = int((df["direction"] == "improver").sum())
        n_decliner = int((df["direction"] == "decliner").sum())

        # Does crossing status relate to grade? (descriptive -- small n likely, exploratory only)
        crossers_grade = df.loc[df["crosses"], "FinalMath"].dropna()
        noncrossers_grade = df.loc[~df["crosses"], "FinalMath"].dropna()

        print(f"\n#### {construct} ####")
        print(f"  N students with a usable growth-curve fit: {n_total}")
        print(f"  Crossover students: {n_cross} ({100*n_cross/n_total:.1f}%) "
              f"-- {n_improver} improver, {n_decliner} decliner")
        if len(crossers_grade) >= 5 and len(noncrossers_grade) >= 5:
            print(f"  Mean FinalMath -- crossers: {crossers_grade.mean():.2f} (n={len(crossers_grade)}), "
                  f"non-crossers: {noncrossers_grade.mean():.2f} (n={len(noncrossers_grade)})")

        summary_rows.append({
            "construct": construct, "n_total": n_total, "n_crossers": n_cross,
            "pct_crossers": 100*n_cross/n_total, "n_improver": n_improver, "n_decliner": n_decliner,
            "mean_grade_crossers": crossers_grade.mean() if len(crossers_grade) else np.nan,
            "mean_grade_noncrossers": noncrossers_grade.mean() if len(noncrossers_grade) else np.nan,
        })

    full_df = pd.concat(all_rows, ignore_index=True)
    full_df.to_csv(OUT_CSV, index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_SUMMARY_CSV, index=False)
    print(f"\nWrote {OUT_CSV} and {OUT_SUMMARY_CSV}")


if __name__ == "__main__":
    main()
