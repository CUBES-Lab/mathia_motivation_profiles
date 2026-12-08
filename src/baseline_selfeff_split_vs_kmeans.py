import os
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.stats import ttest_ind


# ---- Input paths (kept consistent with the original script) ----
survey_file_path = 'data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx'
performance_file_path = 'data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv'


def _to_datetime_series(s: pd.Series) -> pd.Series:
    """
    Best-effort conversion of the survey EndTime column to datetime.
    Handles Excel datetimes, pandas timestamps, and common date strings.
    """
    if np.issubdtype(s.dtype, np.datetime64):
        return s

    # Try pandas' parser first (works for many string formats)
    dt = pd.to_datetime(s, errors='coerce', infer_datetime_format=True)

    # If everything failed, try mm/dd/YYYY explicitly
    if dt.isna().all():
        dt = pd.to_datetime(s, errors='coerce', format='%m/%d/%Y')

    return dt


def load_baseline_selfeff(survey_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract one baseline (first observed) situational self-efficacy score per student.

    Returns a df with columns:
      - StudentId
      - baseline_selfeff
      - baseline_time
    """
    df = survey_df.copy()

    # Normalize missing markers and numeric conversion
    if 'SumSelfeff' not in df.columns:
        raise KeyError("Expected column 'SumSelfeff' in the survey dataframe.")

    df = df.replace('.', np.nan)
    df['SumSelfeff'] = pd.to_numeric(df['SumSelfeff'], errors='coerce')

    if 'EndTime' not in df.columns:
        raise KeyError("Expected column 'EndTime' in the survey dataframe.")

    df['EndTime_dt'] = _to_datetime_series(df['EndTime'])

    # Keep only rows with valid self-efficacy values and timestamps
    df = df[~df['SumSelfeff'].isna()].copy()
    df = df[~df['EndTime_dt'].isna()].copy()

    # For each student, take the earliest timestamped response
    df = df.sort_values(['StudentId', 'EndTime_dt'])
    baseline = df.groupby('StudentId', as_index=False).first()

    return baseline[['StudentId', 'SumSelfeff', 'EndTime_dt']].rename(
        columns={'SumSelfeff': 'baseline_selfeff', 'EndTime_dt': 'baseline_time'}
    )


def load_final_grades(perf_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract one final grade per student from the performance file.

    Returns a df with columns:
      - StudentId
      - final_grade
    """
    if 'ID' not in perf_df.columns:
        raise KeyError("Expected column 'ID' in the performance dataframe.")
    if 'PriorFinalGrade' not in perf_df.columns:
        raise KeyError("Expected column 'PriorFinalGrade' in the performance dataframe.")

    g = perf_df[['ID', 'PriorFinalGrade']].copy()

    # Clean to numeric; treat blanks and sentinel '999' as missing
    g['PriorFinalGrade'] = g['PriorFinalGrade'].replace(' ', np.nan)
    g['PriorFinalGrade'] = pd.to_numeric(g['PriorFinalGrade'], errors='coerce')
    g.loc[g['PriorFinalGrade'] == 999, 'PriorFinalGrade'] = np.nan

    g = g.dropna(subset=['PriorFinalGrade']).copy()
    g = g.rename(columns={'ID': 'StudentId', 'PriorFinalGrade': 'final_grade'})

    # If duplicates exist, keep the first (or you can aggregate)
    g = g.groupby('StudentId', as_index=False).first()

    return g


def summarize_grades(df: pd.DataFrame, group_col: str, label_map=None, title="") -> None:
    """
    Print group sizes, mean/sd, and Welch's t-test for final grades by group.
    """
    if label_map is None:
        label_map = {}

    groups = sorted(df[group_col].dropna().unique().tolist())
    print("\n" + ("=" * 80))
    print(title)
    print("-" * 80)

    stats = []
    for g in groups:
        sub = df[df[group_col] == g]['final_grade'].astype(float)
        stats.append(sub.values)
        name = label_map.get(g, str(g))
        print(f"Group {name}: n={len(sub)}, mean={sub.mean():.2f}, sd={sub.std(ddof=1):.2f}")

    if len(stats) == 2:
        t, p = ttest_ind(stats[0], stats[1], equal_var=False, nan_policy='omit')
        diff = np.nanmean(stats[1]) - np.nanmean(stats[0])
        print(f"Welch t-test: diff(mean)= {diff:.2f}, t={t:.3f}, p={p:.4g}")
    else:
        print("Note: Welch t-test printed only for exactly 2 groups.")


def plot_grade_distributions(df: pd.DataFrame, group_col: str, out_png: str, label_map=None, title="") -> None:
    """
    Save a simple grade distribution plot (boxplot + jitter) for two groups.
    """
    if label_map is None:
        label_map = {}

    groups = sorted(df[group_col].dropna().unique().tolist())
    if len(groups) != 2:
        print(f"Skipping plot '{out_png}' because {group_col} has {len(groups)} groups (expected 2).")
        return

    g0, g1 = groups
    y0 = df[df[group_col] == g0]['final_grade'].astype(float).values
    y1 = df[df[group_col] == g1]['final_grade'].astype(float).values

    plt.figure(figsize=(7, 4))
    plt.boxplot([y0, y1], labels=[label_map.get(g0, str(g0)), label_map.get(g1, str(g1))])
    # jittered points
    rng = np.random.default_rng(42)
    x0 = 1 + rng.normal(0, 0.04, size=len(y0))
    x1 = 2 + rng.normal(0, 0.04, size=len(y1))
    plt.scatter(x0, y0, alpha=0.35)
    plt.scatter(x1, y1, alpha=0.35)
    plt.ylabel("Final grade")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def median_split_labels(x: np.ndarray) -> np.ndarray:
    med = np.nanmedian(x)
    # Deterministic: ties go to "high" group
    return (x >= med).astype(int), med


def kmeans_1d_labels(x: np.ndarray) -> np.ndarray:
    """
    KMeans(k=2) on 1D baseline self-efficacy.
    Labels are returned as 0=lower-mean cluster, 1=higher-mean cluster.
    """
    x = x.reshape(-1, 1)
    z = StandardScaler().fit_transform(x)

    km = KMeans(n_clusters=2, random_state=42)
    raw = km.fit_predict(z)

    means = {lab: float(np.mean(x[raw == lab])) for lab in [0, 1]}
    low_lab = min(means, key=means.get)
    high_lab = 1 - low_lab
    mapped = np.where(raw == low_lab, 0, 1)
    return mapped, means


def run():
    survey_df = pd.read_excel(survey_file_path)
    perf_df = pd.read_csv(performance_file_path)

    base = load_baseline_selfeff(survey_df)
    grades = load_final_grades(perf_df)

    merged = base.merge(grades, on='StudentId', how='inner')
    merged = merged.dropna(subset=['baseline_selfeff', 'final_grade']).copy()

    print(f"Students with baseline situational self-efficacy AND final grade: n={len(merged)}")

    # ---- Median split ----
    med_labels, med = median_split_labels(merged['baseline_selfeff'].to_numpy(dtype=float))
    merged['baseline_median_group'] = med_labels
    summarize_grades(
        merged,
        group_col='baseline_median_group',
        label_map={0: 'low ( < median )', 1: 'high ( >= median )'},
        title=f"Baseline self-efficacy median split (median={med:.3f})"
    )
    plot_grade_distributions(
        merged,
        group_col='baseline_median_group',
        out_png='results/final_grades_baseline_selfeff_median_split.png',
        label_map={0: 'low', 1: 'high'},
        title="Final grades by baseline self-efficacy (median split)"
    )

    # ---- KMeans(k=2) on baseline self-efficacy (1D) ----
    km_labels, km_means = kmeans_1d_labels(merged['baseline_selfeff'].to_numpy(dtype=float))
    merged['baseline_kmeans_group'] = km_labels
    summarize_grades(
        merged,
        group_col='baseline_kmeans_group',
        label_map={0: 'lower-SE cluster', 1: 'higher-SE cluster'},
        title=f"Baseline self-efficacy KMeans(k=2) (cluster means: low={km_means[min(km_means, key=km_means.get)]:.3f}, high={km_means[max(km_means, key=km_means.get)]:.3f})"
    )
    plot_grade_distributions(
        merged,
        group_col='baseline_kmeans_group',
        out_png='results/final_grades_baseline_selfeff_kmeans_k2.png',
        label_map={0: 'lower-SE', 1: 'higher-SE'},
        title="Final grades by baseline self-efficacy (KMeans k=2)"
    )

    # ---- Export a compact comparison table ----
    out_csv = 'results/baseline_selfeff_groups_and_grades.csv'
    merged[['StudentId', 'baseline_time', 'baseline_selfeff', 'final_grade',
            'baseline_median_group', 'baseline_kmeans_group']].to_csv(out_csv, index=False)
    print(f"\nWrote: {out_csv}")
    print("Wrote: results/final_grades_baseline_selfeff_median_split.png")
    print("Wrote: results/final_grades_baseline_selfeff_kmeans_k2.png")


if __name__ == "__main__":
    run()
