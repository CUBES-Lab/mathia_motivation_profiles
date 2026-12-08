"""rq2_joint_multidim_baseline_vs_trajectory_grade_test.py

Joint (multi-dimensional) version of the RQ2 incremental-value test, per Brandon's 2026-09-18
feedback: testing each construct's trajectory contribution one at a time (as
rq2_baseline_vs_trajectory_incremental_grade_test.py did) doesn't match this project's actual goal of
identifying motivational PROFILES that combine SelfEff/MAP/PAP/PAV simultaneously. This script
replaces the four separate per-construct nested tests with a single joint nested regression across
all four constructs' baseline and trajectory (slope) information at once.

    Model A (joint baseline profile):
        FinalMath ~ Baseline_SelfEff_z + Baseline_MAP_z + Baseline_PAP_z + Baseline_PAV_z

    Model B (joint baseline profile + joint trajectory):
        Model A + Slope_SelfEff_z + Slope_MAP_z + Slope_PAP_z + Slope_PAV_z

Single nested F-test: does the block of 4 trajectory slopes, taken together, explain significantly
more FinalMath variance than the block of 4 baseline scores alone? This is one omnibus test (no
multiple-comparison correction needed across constructs, unlike the per-construct version), and it's
the direct multi-dimensional analog of "does adding trajectory-over-time information add value beyond
a baseline motivational profile."

Sample: students with a valid baseline score AND a valid growth-curve BLUP (RandomSlope_z,
RandomIntercept_z) AND a non-missing FinalMath for ALL FOUR constructs simultaneously (stricter than
the per-construct version, which only required each construct's own data separately) -- this is what
"joint" requires, and the resulting N is reported.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
OUT_CSV = "results/rq2_joint_multidim_baseline_vs_trajectory_grade_test_results.csv"


def LoadRawBaseline(construct):
    col = RAW_SCORE_COLS[construct]
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EndTime"] = pd.to_datetime(df["EndTime"], errors="coerce")
    df = df.dropna(subset=[col, "EndTime"]).copy()
    df = df.sort_values(["StudentId", "EndTime"])
    baseline = df.groupby("StudentId", as_index=False).first()
    return baseline[["StudentId", col]].rename(columns={col: f"Baseline_{construct}"})


def BuildJointDataset():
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

    merged = merged.dropna().reset_index(drop=True)

    # Sanity check: FinalMath should be identical across constructs (same source performance file,
    # joined the same way each time) -- confirm rather than assume.
    fm = merged[final_math_cols]
    max_spread = (fm.max(axis=1) - fm.min(axis=1)).max()
    if max_spread > 1e-9:
        raise ValueError(f"FinalMath differs across construct files by up to {max_spread} -- investigate before proceeding.")
    merged["FinalMath"] = merged[final_math_cols[0]]
    merged = merged.drop(columns=final_math_cols)
    return merged


def ZScore(s):
    return (s - s.mean()) / s.std(ddof=1)


def main():
    df = BuildJointDataset()
    n = len(df)
    print(f"Joint analysis sample (all 4 constructs simultaneously): N={n}\n")

    baseline_cols, slope_cols, intercept_cols = [], [], []
    for construct in CONSTRUCTS:
        bcol, scol, icol = f"Baseline_{construct}_z", f"Slope_{construct}", f"Intercept_{construct}"
        df[bcol] = ZScore(df[f"Baseline_{construct}"])
        baseline_cols.append(bcol)
        slope_cols.append(scol)          # already z-scored by the R script
        intercept_cols.append(icol)      # already z-scored by the R script

    y = df["FinalMath"].to_numpy(dtype=float)

    # Multicollinearity check among the 4 baseline constructs (they may correlate with each other,
    # which doesn't invalidate the omnibus F-test but matters for interpreting individual coefficients)
    baseline_corr = df[baseline_cols].corr()
    print("Pairwise correlation among the 4 baseline (z) scores:")
    print(baseline_corr.round(3).to_string())
    print()

    # Model A: joint baseline profile only
    Xa = sm.add_constant(df[baseline_cols].to_numpy(dtype=float))
    model_a = sm.OLS(y, Xa).fit()

    # Model B: joint baseline profile + joint trajectory (all 4 slopes)
    Xb = sm.add_constant(df[baseline_cols + slope_cols].to_numpy(dtype=float))
    model_b = sm.OLS(y, Xb).fit()

    f_test = model_b.compare_f_test(model_a)  # (F, p, df_diff)

    print(f"Model A (joint baseline, 4 predictors): R2={model_a.rsquared:.4f}, "
          f"omnibus F-p={model_a.f_pvalue:.5f}")
    print(f"Model B (joint baseline + joint slopes, 8 predictors): R2={model_b.rsquared:.4f}, "
          f"omnibus F-p={model_b.f_pvalue:.5f}")
    print(f"Delta R2 = {model_b.rsquared - model_a.rsquared:.4f}")
    print(f"\nJOINT incremental test (do all 4 slopes together add value beyond all 4 baselines together):")
    print(f"  F({f_test[2]:.0f}, {int(model_b.df_resid)}) = {f_test[0]:.4f}, p = {f_test[1]:.5f}")

    print("\nModel B individual coefficients (descriptive -- not separately multiple-comparison "
          "corrected, since the omnibus F-test above is the primary joint test):")
    coef_names = ["const"] + baseline_cols + slope_cols
    for name, beta, p in zip(coef_names, model_b.params, model_b.pvalues):
        print(f"  {name:20s} beta={beta: .4f}  p={p:.4f}")

    # Secondary robustness check: add growth-model intercepts too (Model C), same logic as the
    # per-construct version -- does the slope conclusion hold if the fuller-trajectory level
    # estimate is in the model alongside the single-early-observation baseline?
    Xc = sm.add_constant(df[baseline_cols + intercept_cols + slope_cols].to_numpy(dtype=float))
    model_c = sm.OLS(y, Xc).fit()
    f_test_c = model_c.compare_f_test(
        sm.OLS(y, sm.add_constant(df[baseline_cols + intercept_cols].to_numpy(dtype=float))).fit()
    )
    print(f"\nRobustness check -- Model C (baseline + growth-intercept + slope, all jointly), "
          f"slope block added last:")
    print(f"  R2={model_c.rsquared:.4f}, incremental F({f_test_c[2]:.0f}, {int(model_c.df_resid)}) "
          f"= {f_test_c[0]:.4f}, p = {f_test_c[1]:.5f}")

    results_df = pd.DataFrame([{
        "n": n,
        "modelA_r2": model_a.rsquared,
        "modelA_omnibus_p": model_a.f_pvalue,
        "modelB_r2": model_b.rsquared,
        "modelB_delta_r2": model_b.rsquared - model_a.rsquared,
        "joint_incremental_F": f_test[0],
        "joint_incremental_df_num": f_test[2],
        "joint_incremental_df_denom": model_b.df_resid,
        "joint_incremental_p": f_test[1],
        "modelC_r2": model_c.rsquared,
        "modelC_incremental_p_slopes_after_intercepts": f_test_c[1],
    }])
    results_df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
