"""rq2_baseline_vs_trajectory_incremental_grade_test.py

Direct test of Brandon's reframed RQ2 (2026-09-18): "if there are meaningful differences between
students using just the very beginning of the course (baseline / Q0 data), what ADDITIONAL
information do we glean if we include trajectory-based information collected over time?"

This is an incremental-validity / hierarchical regression design, not a new clustering exercise:

    Model A (baseline only):      FinalMath ~ Baseline_z
    Model B (baseline + slope):   FinalMath ~ Baseline_z + Slope_z

"Baseline_z" is each student's first-observed raw summed survey score (same extraction as
rq1_raw_finalmath_direct.py's LoadRawBaseline -- sorted by EndTime, first row per student), z-scored
within the analysis sample. "Slope_z" is the classroom-adjusted growth-curve random-slope BLUP from
the day-indexed raw-sum-score growth model (growth_mixture_hierarchical_sumscore_blups_<construct>.csv)
-- i.e. how that student's raw score trended across the semester, independent of the growth model's
random-intercept term (which is deliberately NOT added to Model B here, since it's a re-estimate of
the same "typical level" construct Baseline_z already captures from a single early observation, not
new information about change over time; it's reported separately below as a secondary check).

Primary test per construct: the nested-model F-test for whether Model B explains significantly more
FinalMath variance than Model A (i.e., does Slope_z add anything once Baseline_z is already known).
One primary p-value per construct, Holm+BH corrected across the 4-construct family, matching this
project's standard design.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
OUT_CSV = "results/rq2_baseline_vs_trajectory_incremental_grade_test_results.csv"


def LoadRawBaseline(construct):
    col = RAW_SCORE_COLS[construct]
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EndTime"] = pd.to_datetime(df["EndTime"], errors="coerce")
    df = df.dropna(subset=[col, "EndTime"]).copy()
    df = df.sort_values(["StudentId", "EndTime"])
    baseline = df.groupby("StudentId", as_index=False).first()
    return baseline[["StudentId", col]].rename(columns={col: "baseline_raw"})


def RunOneConstruct(construct):
    baseline_df = LoadRawBaseline(construct)
    blup_df = pd.read_csv(BLUP_CSV_TEMPLATE % construct, dtype={"StudentId": str})

    merged = blup_df.merge(baseline_df, on="StudentId", how="inner")
    merged = merged.dropna(subset=["baseline_raw", "RandomSlope_z", "RandomIntercept_z", "FinalMath"])
    merged = merged.reset_index(drop=True)

    merged["Baseline_z"] = (merged["baseline_raw"] - merged["baseline_raw"].mean()) / merged["baseline_raw"].std(ddof=1)

    y = merged["FinalMath"].to_numpy(dtype=float)
    baseline_z = merged["Baseline_z"].to_numpy(dtype=float)
    slope_z = merged["RandomSlope_z"].to_numpy(dtype=float)
    intercept_z = merged["RandomIntercept_z"].to_numpy(dtype=float)
    n = len(merged)

    # Model A: baseline only
    Xa = sm.add_constant(baseline_z)
    model_a = sm.OLS(y, Xa).fit()

    # Model B: baseline + slope (the RQ2 test)
    Xb = sm.add_constant(np.column_stack([baseline_z, slope_z]))
    model_b = sm.OLS(y, Xb).fit()

    # Nested F-test: does adding Slope_z significantly improve on Model A?
    f_test = model_b.compare_f_test(model_a)  # (F stat, p-value, df diff)

    # Secondary/descriptive: does the growth model's own (fuller-trajectory) level estimate
    # (RandomIntercept_z) beat the single-early-observation Baseline_z, and does adding it change
    # the slope-incremental-value conclusion? Model C = baseline + intercept + slope.
    Xc = sm.add_constant(np.column_stack([baseline_z, intercept_z, slope_z]))
    model_c = sm.OLS(y, Xc).fit()

    corr_baseline_intercept = np.corrcoef(baseline_z, intercept_z)[0, 1]

    return {
        "construct": construct,
        "n": n,
        "modelA_r2": model_a.rsquared,
        "modelA_baseline_p": model_a.pvalues[1],
        "modelB_r2": model_b.rsquared,
        "modelB_delta_r2": model_b.rsquared - model_a.rsquared,
        "modelB_baseline_beta": model_b.params[1],
        "modelB_baseline_p": model_b.pvalues[1],
        "modelB_slope_beta": model_b.params[2],
        "modelB_slope_p": model_b.pvalues[2],
        "incremental_F": f_test[0],
        "incremental_p_raw": f_test[1],
        "corr_baseline_vs_growth_intercept": corr_baseline_intercept,
        "modelC_r2": model_c.rsquared,
        "modelC_intercept_p": model_c.pvalues[2],
        "modelC_slope_p": model_c.pvalues[3],
    }


def main():
    rows = [RunOneConstruct(c) for c in CONSTRUCTS]
    results_df = pd.DataFrame(rows)

    _, holm_p, _, _ = multipletests(results_df["incremental_p_raw"], method="holm")
    _, bh_p, _, _ = multipletests(results_df["incremental_p_raw"], method="fdr_bh")
    results_df["incremental_holm_p"] = holm_p
    results_df["incremental_bh_p"] = bh_p
    results_df = results_df.sort_values("incremental_holm_p").reset_index(drop=True)

    results_df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    print(results_df[["construct", "n", "modelA_r2", "modelA_baseline_p",
                       "modelB_r2", "modelB_delta_r2", "modelB_slope_beta", "modelB_slope_p",
                       "incremental_F", "incremental_p_raw", "incremental_holm_p", "incremental_bh_p"]
                      ].to_string(index=False))

    n_holm = (results_df["incremental_holm_p"] < 0.05).sum()
    n_bh = (results_df["incremental_bh_p"] < 0.05).sum()
    print(f"\n{n_holm}/{len(results_df)} constructs: trajectory (slope) adds significant incremental "
          f"value beyond baseline (Holm); {n_bh}/{len(results_df)} (BH-FDR)")
    print("\nSecondary check -- baseline (single early obs.) vs. growth-model intercept (whole-trajectory level):")
    print(results_df[["construct", "corr_baseline_vs_growth_intercept", "modelC_r2",
                       "modelC_intercept_p", "modelC_slope_p"]].to_string(index=False))
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
