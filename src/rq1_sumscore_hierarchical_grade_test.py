"""rq1_sumscore_hierarchical_grade_test.py

Standard-design grade test for the raw-sum-score day-indexed hierarchical clustering (K=2, chosen
per construct via silhouette/gap-stat/bootstrap-Jaccard/SmallestClassPctN -- NOT via the
GradeKruskalP_DO_NOT_USE_FOR_K_SELECTION column, which fit_sumscore_growth_params_hierarchical_
clusters.R reports but explicitly flags as not for K-selection).

Mirrors this project's standard test design (Mann-Whitney primary + Welch/Cohen's d cross-check),
Holm + BH-FDR corrected across the 4-construct family, matching every other findings doc in this
project (rq1-survey-level-clustering-findings.md, rq1_early_profile_vs_grade_all_constructs.py,
etc.) -- rather than reporting the R script's built-in (uncorrected, Kruskal-Wallis) p-value as
final.
"""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind
from statsmodels.stats.multitest import multipletests

PERF_CSV = "data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv"
CLASS_ASSIGNMENT_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_class_assignments_%s_k_2.csv"
CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
OUT_CSV = "results/rq1_sumscore_hierarchical_grade_test_results.csv"


def LoadFinalMathDirect():
    perf_df = pd.read_csv(PERF_CSV)
    g = perf_df[["ID", "FinalMath"]].copy()
    g["FinalMath"] = g["FinalMath"].replace(" ", np.nan)
    g["FinalMath"] = pd.to_numeric(g["FinalMath"], errors="coerce")
    g.loc[g["FinalMath"] == 999, "FinalMath"] = np.nan
    g = g.dropna(subset=["FinalMath"]).rename(columns={"ID": "StudentId", "FinalMath": "grade"})
    return g.groupby("StudentId", as_index=False).first()


def RunOneConstruct(construct, grade_df):
    assign_df = pd.read_csv(CLASS_ASSIGNMENT_TEMPLATE % construct, dtype={"StudentId": str})
    merged = assign_df.merge(grade_df, on="StudentId", how="inner").dropna(subset=["grade"])

    y1 = merged.loc[merged["Class"] == 1, "grade"].to_numpy(dtype=float)
    y2 = merged.loc[merged["Class"] == 2, "grade"].to_numpy(dtype=float)

    u_stat, p_mw = mannwhitneyu(y1, y2, alternative="two-sided")
    t_stat, p_welch = ttest_ind(y1, y2, equal_var=False)

    pooled_sd = np.sqrt(((len(y1) - 1) * np.var(y1, ddof=1) + (len(y2) - 1) * np.var(y2, ddof=1)) /
                         (len(y1) + len(y2) - 2))
    cohens_d = (np.mean(y2) - np.mean(y1)) / pooled_sd if pooled_sd > 0 else np.nan

    return {
        "construct": construct,
        "n_total": len(merged),
        "n_class1": len(y1), "n_class2": len(y2),
        "mean_class1": np.mean(y1), "mean_class2": np.mean(y2),
        "cohens_d": cohens_d,
        "mann_whitney_u": u_stat, "raw_p": p_mw,
        "welch_t": t_stat, "welch_p": p_welch,
    }


def main():
    grade_df = LoadFinalMathDirect()
    rows = [RunOneConstruct(c, grade_df) for c in CONSTRUCTS]
    results_df = pd.DataFrame(rows)

    raw_p = results_df["raw_p"].to_numpy()
    _, holm_p, _, _ = multipletests(raw_p, method="holm")
    _, bh_p, _, _ = multipletests(raw_p, method="fdr_bh")
    results_df["holm_p"] = holm_p
    results_df["bh_p"] = bh_p

    results_df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(results_df[["construct", "n_total", "n_class1", "n_class2", "mean_class1", "mean_class2",
                       "cohens_d", "raw_p", "welch_p", "holm_p", "bh_p"]].to_string(index=False))
    n_holm = (results_df["holm_p"] < 0.05).sum()
    n_bh = (results_df["bh_p"] < 0.05).sum()
    print(f"\n{n_holm}/{len(results_df)} survive Holm, {n_bh}/{len(results_df)} survive BH-FDR")
    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
