"""rq2_joint_multidim_classroom_prior_grade_robustness_test.py

Robustness extension of rq2_joint_multidim_baseline_vs_trajectory_grade_test.py, per
Section 3.3 (Joint Multi-Dimensional Regression Models) of the manuscript: does the joint
baseline profile's association with FinalMath, and trajectory's incremental value beyond it,
survive once classroom membership and prior-year grade are controlled for.

Two designs are run:

  Design 1 (complete-case, requires PriorFinalGrade):
      Cov   = FinalMath ~ Classroom + PriorFinalGrade_z
      A'    = Cov + joint baseline profile (4 z-scored constructs)
      B'    = A' + joint trajectory (4 z-scored slopes)
      F-test Cov vs A'  -- does baseline survive classroom + prior grade adjustment
      F-test A'  vs B'  -- does trajectory add value beyond baseline once adjusted

  Design 2 (full joint sample, no PriorFinalGrade required):
      Cov2  = FinalMath ~ Classroom
      A''   = Cov2 + joint baseline profile
      B''   = A'' + joint trajectory
      F-test Cov2 vs A''
      F-test A''  vs B''

Classroom is entered as a set of dummy variables with 5 observed levels plus an explicit
"Unknown" level for students with no resolvable classroom match (same convention as the
growth-curve model's classroom fixed effect), using treatment coding so "Unknown" contributes
its own estimated effect rather than being folded into a reference level.

Sample construction reuses BuildJointDataset() from the sibling script unchanged (all four
constructs' baseline + growth-curve BLUP data, inner-joined on StudentId).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
PERF_CSV = "data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv"
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
OUT_CSV = "results/rq2_joint_multidim_classroom_prior_grade_robustness_test_results.csv"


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

    fm = merged[final_math_cols]
    max_spread = (fm.max(axis=1) - fm.min(axis=1)).max()
    if max_spread > 1e-9:
        raise ValueError(f"FinalMath differs across construct files by up to {max_spread} -- investigate before proceeding.")
    merged["FinalMath"] = merged[final_math_cols[0]]
    merged = merged.drop(columns=final_math_cols)
    return merged


def NormalizeClassroom(class_title):
    import re
    if not isinstance(class_title, str):
        return np.nan
    title = class_title.strip()
    if not title:
        return np.nan
    title = re.sub(r"\s*-\s*Expression\b.*$", "", title, flags=re.IGNORECASE).strip()
    return title if title else np.nan


def LoadClassroom():
    perf_df = pd.read_csv(PERF_CSV)
    g = perf_df[["ID", "ClassTitle"]].copy()
    g["Classroom"] = g["ClassTitle"].apply(NormalizeClassroom)
    g["Classroom"] = g["Classroom"].fillna("Unknown")
    g = g.rename(columns={"ID": "StudentId"}).drop(columns=["ClassTitle"])
    return g.groupby("StudentId", as_index=False).first()


def LoadPriorFinalGrade():
    perf_df = pd.read_csv(PERF_CSV)
    g = perf_df[["ID", "PriorFinalGrade"]].copy()
    g["PriorFinalGrade"] = g["PriorFinalGrade"].replace(" ", np.nan)
    g["PriorFinalGrade"] = pd.to_numeric(g["PriorFinalGrade"], errors="coerce")
    g.loc[g["PriorFinalGrade"] == 999, "PriorFinalGrade"] = np.nan
    g = g.dropna(subset=["PriorFinalGrade"]).rename(columns={"ID": "StudentId", "PriorFinalGrade": "PriorFinalGrade"})
    return g.groupby("StudentId", as_index=False).first()


def ZScore(s):
    return (s - s.mean()) / s.std(ddof=1)


def ClassroomDummies(df, classroom_col="Classroom"):
    """Treatment-coded dummies, one column per level after the first (alphabetical reference),
    so 'Unknown' gets its own estimated coefficient rather than being absorbed as the reference."""
    dummies = pd.get_dummies(df[classroom_col], prefix="Classroom", drop_first=True)
    return dummies.astype(float)


def FitAndReport(label, X_restricted, X_full, y, restricted_name, full_name):
    Xr = sm.add_constant(X_restricted.to_numpy(dtype=float))
    Xf = sm.add_constant(X_full.to_numpy(dtype=float))
    model_r = sm.OLS(y, Xr).fit()
    model_f = sm.OLS(y, Xf).fit()
    f_test = model_f.compare_f_test(model_r)
    print(f"{label}")
    print(f"  {restricted_name}: R2={model_r.rsquared:.4f}")
    print(f"  {full_name}: R2={model_f.rsquared:.4f}  (delta R2 = {model_f.rsquared - model_r.rsquared:.4f})")
    print(f"  F({f_test[2]:.0f}, {int(model_f.df_resid)}) = {f_test[0]:.4f}, p = {f_test[1]:.5f}")
    print()
    return model_r, model_f, f_test


def RunDesign(label, df, baseline_cols, slope_cols, classroom_cols, prior_grade_col=None):
    y = df["FinalMath"].to_numpy(dtype=float)
    n = len(df)
    print(f"=== {label}: N={n} ===\n")

    cov_cols = list(classroom_cols)
    if prior_grade_col is not None:
        cov_cols = cov_cols + [prior_grade_col]

    X_cov = df[cov_cols]
    X_cov_baseline = df[cov_cols + baseline_cols]
    X_cov_baseline_slope = df[cov_cols + baseline_cols + slope_cols]

    _, model_a, f_a = FitAndReport(
        "Baseline profile vs. covariates alone",
        X_cov, X_cov_baseline, y,
        "covariates only", "covariates + baseline profile",
    )
    model_a2, model_b, f_b = FitAndReport(
        "Trajectory vs. covariates + baseline profile",
        X_cov_baseline, X_cov_baseline_slope, y,
        "covariates + baseline profile", "covariates + baseline + trajectory",
    )

    return {
        "design": label,
        "n": n,
        "baseline_r2": model_a2.rsquared,
        "baseline_incremental_F": f_a[0],
        "baseline_incremental_p": f_a[1],
        "full_r2": model_b.rsquared,
        "trajectory_incremental_F": f_b[0],
        "trajectory_incremental_p": f_b[1],
    }


def main():
    df = BuildJointDataset()
    classroom_df = LoadClassroom()
    prior_grade_df = LoadPriorFinalGrade()
    prior_grade_df["PriorFinalGrade_z"] = ZScore(prior_grade_df["PriorFinalGrade"])

    df = df.merge(classroom_df, on="StudentId", how="left")
    df["Classroom"] = df["Classroom"].fillna("Unknown")

    baseline_cols, slope_cols = [], []
    for construct in CONSTRUCTS:
        bcol, scol = f"Baseline_{construct}_z", f"Slope_{construct}"
        df[bcol] = ZScore(df[f"Baseline_{construct}"])
        baseline_cols.append(bcol)
        slope_cols.append(scol)

    results = []

    # Design 2 first: full joint sample, classroom only, no PriorFinalGrade required.
    classroom_dummies_full = ClassroomDummies(df)
    df_design2 = pd.concat([df, classroom_dummies_full], axis=1)
    results.append(RunDesign(
        "Design 2 (classroom only, full joint sample)",
        df_design2, baseline_cols, slope_cols, list(classroom_dummies_full.columns),
    ))

    # Design 1: complete-case subsample with PriorFinalGrade available.
    df_cc = df.merge(prior_grade_df[["StudentId", "PriorFinalGrade_z"]], on="StudentId", how="inner")
    classroom_dummies_cc = ClassroomDummies(df_cc)
    df_cc = pd.concat([df_cc, classroom_dummies_cc], axis=1)
    results.append(RunDesign(
        "Design 1 (classroom + prior grade, complete-case)",
        df_cc, baseline_cols, slope_cols, list(classroom_dummies_cc.columns),
        prior_grade_col="PriorFinalGrade_z",
    ))

    pd.DataFrame(results).to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
