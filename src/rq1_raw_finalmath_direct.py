"""rq1_raw_finalmath_direct.py

Follow-up to rq1_early_profile_vs_grade_raw_scores.py. That script's "FinalMath" arm merged against
FinalMath via this project's survey_level_trajectory_<construct>.csv files -- which turn out to
already be a filtered subsample (277 of 371 raw-survey students overall, fewer per construct), built
for a different pipeline (CFA/growth-curve eligibility). That means the earlier raw+FinalMath result
confounded two changes at once: (a) a different, more correct outcome variable (FinalMath = this
course's own final grade, vs PriorFinalGrade = a prior/baseline grade, confirmed via the column-labels
file and via FinalMath correlating r=.961 with avg(Q1-4Math) but only r=.665 with PriorFinalGrade),
and (b) a smaller, non-randomly-filtered sample.

This script isolates (a) from (b): merge the SAME raw first-observed baseline score directly against
FinalMath pulled straight from the performance CSV (same join method as LoadPriorFinalGrade), not
through the trajectory file. This is now a true apples-to-apples comparison against the
raw+PriorFinalGrade run: same source survey file, same baseline extraction, same direct StudentId/ID
join -- only the grade column differs.
"""

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, ttest_ind, pearsonr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm

SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
PERF_CSV = "data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv"

RAW_SCORE_COLS = {
    "SelfEff": "SumSelfeff",
    "MAP": "SumAgo-map",
    "PAP": "SumAgo-pap",
    "PAV": "SumAgo-pav",
}
OUT_CSV = "results/rq1_raw_finalmath_direct_results.csv"
RANDOM_SEED = 42


def LoadRawBaseline(construct):
    col = RAW_SCORE_COLS[construct]
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df["EndTime"] = pd.to_datetime(df["EndTime"], errors="coerce")
    df = df.dropna(subset=[col, "EndTime"]).copy()
    df = df.sort_values(["StudentId", "EndTime"])
    baseline = df.groupby("StudentId", as_index=False).first()
    return baseline[["StudentId", col]].rename(columns={col: "score"})


def LoadGradeDirect(col_name):
    """Direct join against the performance CSV, same method for both grade columns."""
    perf_df = pd.read_csv(PERF_CSV)
    g = perf_df[["ID", col_name]].copy()
    g[col_name] = g[col_name].replace(" ", np.nan)
    g[col_name] = pd.to_numeric(g[col_name], errors="coerce")
    g.loc[g[col_name] == 999, col_name] = np.nan
    g = g.dropna(subset=[col_name]).rename(columns={"ID": "StudentId", col_name: "grade"})
    return g.groupby("StudentId", as_index=False).first()


def ContinuousTest(early):
    x = early["score"].to_numpy(dtype=float)
    y = early["grade"].to_numpy(dtype=float)
    r, _ = pearsonr(x, y)
    X = sm.add_constant(x)
    model = sm.OLS(y, X).fit()
    return {
        "test": "continuous_regression", "n": len(early),
        "effect_size_name": "R2", "effect_size": model.rsquared,
        "raw_p": model.pvalues[1],
        "detail": f"beta={model.params[1]:.4f}, pearson_r={r:.4f}",
    }


def GroupComparisonTest(early, group_labels, test_label, low_name="low", high_name="high"):
    early = early.copy()
    early["group"] = group_labels
    y0 = early.loc[early["group"] == 0, "grade"].to_numpy(dtype=float)
    y1 = early.loc[early["group"] == 1, "grade"].to_numpy(dtype=float)
    u_stat, p_mw = mannwhitneyu(y0, y1, alternative="two-sided")
    t_stat, p_welch = ttest_ind(y0, y1, equal_var=False)
    pooled_sd = np.sqrt(((len(y0) - 1) * np.var(y0, ddof=1) + (len(y1) - 1) * np.var(y1, ddof=1)) /
                         (len(y0) + len(y1) - 2))
    cohens_d = (np.mean(y1) - np.mean(y0)) / pooled_sd if pooled_sd > 0 else np.nan
    return {
        "test": test_label, "n": len(early),
        "effect_size_name": "cohens_d", "effect_size": cohens_d,
        "raw_p": p_mw,
        "detail": (f"n_{low_name}={len(y0)} (mean={np.mean(y0):.2f}), n_{high_name}={len(y1)} "
                   f"(mean={np.mean(y1):.2f}), Welch p={p_welch:.4g} (cross-check)"),
    }


def MedianSplitTest(early):
    x = early["score"].to_numpy(dtype=float)
    med = np.median(x)
    labels = (x >= med).astype(int)
    return GroupComparisonTest(early, labels, "median_split", "low", "high")


def KMeansSplitTest(early, random_state=RANDOM_SEED):
    x = early["score"].to_numpy(dtype=float).reshape(-1, 1)
    z = StandardScaler().fit_transform(x)
    km = KMeans(n_clusters=2, random_state=random_state, n_init=10)
    raw = km.fit_predict(z)
    means = {lab: float(np.mean(x[raw == lab])) for lab in [0, 1]}
    low_lab = min(means, key=means.get)
    labels = np.where(raw == low_lab, 0, 1)
    return GroupComparisonTest(early, labels, "kmeans_split", "lower", "higher")


def RunOneCombo(construct, grade_variant, grade_df):
    raw_baseline = LoadRawBaseline(construct)
    early = raw_baseline.merge(grade_df, on="StudentId", how="inner").dropna(subset=["score", "grade"])
    rows = []
    for test_fn in (ContinuousTest, MedianSplitTest, KMeansSplitTest):
        result = test_fn(early)
        result["construct"] = construct
        result["grade_variant"] = grade_variant
        rows.append(result)
    return rows


def main():
    prior_df = LoadGradeDirect("PriorFinalGrade")
    finalmath_df = LoadGradeDirect("FinalMath")

    all_rows = []
    for construct in RAW_SCORE_COLS:
        all_rows.extend(RunOneCombo(construct, "PriorFinalGrade_direct", prior_df))
        all_rows.extend(RunOneCombo(construct, "FinalMath_direct", finalmath_df))

    results_df = pd.DataFrame(all_rows)
    results_df = results_df[["construct", "grade_variant", "test", "n",
                              "effect_size_name", "effect_size", "raw_p", "detail"]]

    for variant in results_df["grade_variant"].unique():
        mask = results_df["grade_variant"] == variant
        raw_p = results_df.loc[mask, "raw_p"].to_numpy()
        _, holm_p, _, _ = multipletests(raw_p, method="holm")
        _, bh_p, _, _ = multipletests(raw_p, method="fdr_bh")
        results_df.loc[mask, "holm_p"] = holm_p
        results_df.loc[mask, "bh_p"] = bh_p

    results_df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    for variant in results_df["grade_variant"].unique():
        sub = results_df[results_df["grade_variant"] == variant]
        print(f"\n{'=' * 90}\nGrade variant: {variant}\n{'=' * 90}")
        print(sub[["construct", "test", "n", "effect_size_name", "effect_size", "raw_p", "holm_p", "bh_p"]]
              .to_string(index=False))
        n_holm = (sub["holm_p"] < 0.05).sum()
        n_bh = (sub["bh_p"] < 0.05).sum()
        print(f"{n_holm}/{len(sub)} survive Holm, {n_bh}/{len(sub)} survive BH-FDR")

    print(f"\nWrote {OUT_CSV}")


if __name__ == "__main__":
    main()
