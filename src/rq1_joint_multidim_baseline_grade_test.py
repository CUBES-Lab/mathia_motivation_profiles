"""rq1_joint_multidim_baseline_grade_test.py

Joint (multi-dimensional) version of RQ1, for consistency with the joint RQ2 test
(rq2_joint_multidim_baseline_vs_trajectory_grade_test.py), per Brandon's 2026-09-18 request. Tests
whether all four baseline motivational scores, considered together as a single multivariate profile,
predict FinalMath -- rather than four separate per-construct tests
(rq1_raw_finalmath_direct.py / rq1-raw-score-reconciliation-findings.md).

    Model: FinalMath ~ Baseline_SelfEff_z + Baseline_MAP_z + Baseline_PAP_z + Baseline_PAV_z

Single omnibus F-test (whole-model significance) -- no multiple-comparison correction needed, since
this is one joint test, not four. Reuses the same data-construction logic (and therefore the same
N=228 analysis sample) as the joint RQ2 script, so the two are directly comparable link-in-a-chain:
this is "Model A" from that script, reported here as its own standalone RQ1 result with full
individual-coefficient detail.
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
OUT_CSV = "results/rq1_joint_multidim_baseline_grade_test_results.csv"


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
        blup_df = blup_df.rename(columns={"FinalMath": f"FinalMath_{construct}"})[
            ["StudentId", f"FinalMath_{construct}"]]
        final_math_cols.append(f"FinalMath_{construct}")

        combined = baseline_df.merge(blup_df, on="StudentId", how="inner")
        merged = combined if merged is None else merged.merge(combined, on="StudentId", how="inner")

    merged = merged.dropna().reset_index(drop=True)
    fm = merged[final_math_cols]
    max_spread = (fm.max(axis=1) - fm.min(axis=1)).max()
    if max_spread > 1e-9:
        raise ValueError(f"FinalMath differs across construct files by up to {max_spread}")
    merged["FinalMath"] = merged[final_math_cols[0]]
    merged = merged.drop(columns=final_math_cols)
    return merged


def ZScore(s):
    return (s - s.mean()) / s.std(ddof=1)


def main():
    df = BuildJointDataset()
    n = len(df)

    baseline_cols = []
    for construct in CONSTRUCTS:
        bcol = f"Baseline_{construct}_z"
        df[bcol] = ZScore(df[f"Baseline_{construct}"])
        baseline_cols.append(bcol)

    y = df["FinalMath"].to_numpy(dtype=float)
    X = sm.add_constant(df[baseline_cols].to_numpy(dtype=float))
    model = sm.OLS(y, X).fit()

    print(f"Joint baseline model, N={n}")
    print(f"R2={model.rsquared:.4f}, omnibus F({int(model.df_model)}, {int(model.df_resid)})="
          f"{model.fvalue:.4f}, p={model.f_pvalue:.5f}\n")

    coef_names = ["const"] + baseline_cols
    for name, beta, p, se in zip(coef_names, model.params, model.pvalues, model.bse):
        print(f"  {name:20s} beta={beta: .4f}  se={se:.4f}  p={p:.4f}")

    results_df = pd.DataFrame([{
        "n": n, "r2": model.rsquared, "omnibus_F": model.fvalue, "omnibus_p": model.f_pvalue,
        **{f"{name}_beta": beta for name, beta in zip(coef_names, model.params)},
        **{f"{name}_p": p for name, p in zip(coef_names, model.pvalues)},
    }])
    results_df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
