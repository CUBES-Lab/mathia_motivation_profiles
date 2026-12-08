"""rq1_sumscore_blup_predicts_grade_regression.py

Continuous-predictor sibling to rq1_sumscore_hierarchical_grade_test.py / bch_corrected_sumscore_
hierarchical_grade_test.py. Instead of discretizing students into K=2 hierarchical clusters (which
requires trusting a specific partition of the BLUP feature space -- shown to be method-dependent in
the BCH/ARI check), this regresses FinalMath directly on the two continuous, classroom-adjusted
growth-curve BLUPs (RandomIntercept_z, RandomSlope_z) per construct.

This sidesteps the cluster-identifiability question entirely: it tests whether a student's growth-
trajectory level and slope predict their grade, without ever having to decide where the "boundary"
between two motivational groups is. The BLUPs come from a model that already includes Classroom as
a fixed effect (y ~ delta_days * Classroom + (delta_days | subj)), so no further classroom control
is added here -- these are already classroom-adjusted student-level deviations.

Primary test per construct: omnibus F-test for the model
    FinalMath ~ RandomIntercept_z + RandomSlope_z
i.e. does the growth-curve shape jointly predict grade at all. This mirrors this project's standard
"one primary test per construct, Holm+BH across the 4-construct family" design used throughout RQ1.
Individual-predictor coefficients (intercept vs. slope) are reported as secondary/descriptive detail,
not separately corrected -- consistent with how Welch's t-test has been used as a cross-check
alongside Mann-Whitney elsewhere in this project, not as an independently-corrected test.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
FEATURE_COLS = ["RandomIntercept_z", "RandomSlope_z"]
OUT_CSV = "results/rq1_sumscore_blup_predicts_grade_regression_results.csv"


def RunOneConstruct(construct):
    df = pd.read_csv(BLUP_CSV_TEMPLATE % construct, dtype={"StudentId": str})
    df = df.dropna(subset=FEATURE_COLS + ["FinalMath"]).reset_index(drop=True)

    y = df["FinalMath"].to_numpy(dtype=float)
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()
    intercept_coef, slope_coef = model.params[1], model.params[2]
    intercept_p, slope_p = model.pvalues[1], model.pvalues[2]
    intercept_se, slope_se = model.bse[1], model.bse[2]

    return {
        "construct": construct,
        "n": len(df),
        "r_squared": model.rsquared,
        "omnibus_f": model.fvalue,
        "omnibus_p": model.f_pvalue,
        "intercept_beta_std": intercept_coef,
        "intercept_beta_se": intercept_se,
        "intercept_p": intercept_p,
        "slope_beta_std": slope_coef,
        "slope_beta_se": slope_se,
        "slope_p": slope_p,
    }


def main():
    rows = [RunOneConstruct(c) for c in CONSTRUCTS]
    results_df = pd.DataFrame(rows)

    _, holm_p, _, _ = multipletests(results_df["omnibus_p"], method="holm")
    _, bh_p, _, _ = multipletests(results_df["omnibus_p"], method="fdr_bh")
    results_df["omnibus_holm_p"] = holm_p
    results_df["omnibus_bh_p"] = bh_p
    results_df = results_df.sort_values("omnibus_holm_p").reset_index(drop=True)

    results_df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print(results_df[["construct", "n", "r_squared", "omnibus_f", "omnibus_p",
                       "omnibus_holm_p", "omnibus_bh_p",
                       "intercept_beta_std", "intercept_p",
                       "slope_beta_std", "slope_p"]].to_string(index=False))

    n_holm = (results_df["omnibus_holm_p"] < 0.05).sum()
    n_bh = (results_df["omnibus_bh_p"] < 0.05).sum()
    print(f"\n{n_holm}/{len(results_df)} survive Holm (omnibus), {n_bh}/{len(results_df)} survive BH-FDR (omnibus)")
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
