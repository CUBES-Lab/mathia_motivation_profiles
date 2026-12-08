import os
import pandas as pd
import numpy as np
from pathlib import Path

# ========= Configuration =========
IN_CSV  = "data/raw/ds613_student_step_All_Data_1884_2015_0817_114203.csv"
#OUT_ENRICHED_ROWS = "/mnt/data/step_with_mastery_metrics.csv"
OUT_UNIT_SUMMARY  = "data/processed/unit_mastery_summary.csv"

# -----------------------------
# Helpers
# -----------------------------
def find_col(df, candidates, required=False):
    """
    Find a column by trying multiple candidate names, case-insensitive.
    Returns the exact column name from the dataframe if found, otherwise None
    (or raises if required=True).
    """
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower().strip()
        if key in lower_map:
            return lower_map[key]
    if required:
        raise KeyError("Could not find any of: %r. Available: %r" % (candidates, list(df.columns)))
    return None

def to_numeric_inplace(df, cols):
    for c in cols:
        if c is not None and c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

def normalize_cfa_series(s):
    """
    Convert Correct First Attempt-like series to 0/1 floats if it is object.
    Handles strings such as '1','0','true','false','t','f','yes','no'.
    """
    if s.dtype == object:
        mapped = s.astype(str).str.strip().str.lower().map({
            "1": 1, "0": 0,
            "true": 1, "false": 0,
            "t": 1, "f": 0,
            "yes": 1, "no": 0,
            "correct": 1, "incorrect": 0
        })
        s = pd.to_numeric(mapped, errors="coerce")
    else:
        s = pd.to_numeric(s, errors="coerce")
    return s

def _choose_accuracy_column(per_su):
    # prefer CFA%; if not available, try correct ratio; else % time correct
    if "Percentage of Steps Correct First Time" in per_su.columns:
        acc_col = "Percentage of Steps Correct First Time"
        if per_su[acc_col].notna().any():
            return acc_col
    if "Corrects per Step" in per_su.columns and "Incorrects per Step" in per_su.columns:
        denom = per_su["Corrects per Step"].fillna(0) + per_su["Incorrects per Step"].fillna(0)
        ratio = np.where(denom > 0, per_su["Corrects per Step"].fillna(0) / denom, np.nan)
        per_su["Accuracy Proxy (0-1)"] = ratio
        return "Accuracy Proxy (0-1)"
    if "Percent Of Total Step Time Spent Doing Correct Steps" in per_su.columns:
        # convert percentage to 0..1
        per_su["Accuracy Proxy (0-1)"] = per_su["Percent Of Total Step Time Spent Doing Correct Steps"] / 100.0
        if per_su["Accuracy Proxy (0-1)"].notna().any():
            return "Accuracy Proxy (0-1)"
    # nothing usable
    return None

def _ensure_speed_column(per_su):
    # prefer avg_step_time_sec; else compute from total/n
    if "avg_step_time_sec" in per_su.columns and per_su["avg_step_time_sec"].notna().any():
        return "avg_step_time_sec"
    if "total_step_time_sec" in per_su.columns and "n_steps" in per_su.columns:
        with np.errstate(invalid="ignore", divide="ignore"):
            per_su["avg_step_time_fallback"] = per_su["total_step_time_sec"] / per_su["n_steps"]
        return "avg_step_time_fallback"
    return None

def _rank01(s):
    # percentile rank scaled to [0,1]; handles all-NaN or all-ties
    s = pd.Series(s, copy=False)
    if not s.notna().any():
        return pd.Series(np.nan, index=s.index)
    # ranks: method="average" avoids ties exploding
    ranks = s.rank(method="average", na_option="keep")
    mn, mx = ranks.min(skipna=True), ranks.max(skipna=True)
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        # all equal or single non-NaN -> return 0.5 for those rows
        return pd.Series(np.where(s.notna(), 0.5, np.nan), index=s.index)
    return (ranks - mn) / float(mx - mn)

def compute_qmi_within_unit_robust(per_su, unit_col):
    """
    Quick Mastery Index (0..100) per unit, robust to missing and zero-variance cases.
    QMI = 100 * 0.5 * (acc_rank01 + inv_time_rank01),
    where acc_rank01 is percentile rank of accuracy (higher is better),
    and inv_time_rank01 is percentile rank of negative speed (faster is better).
    """
    acc_col = _choose_accuracy_column(per_su)
    speed_col = _ensure_speed_column(per_su)

    # initialize empty column
    per_su["Quick Mastery Index (0-100)"] = np.nan

    # if either input is totally missing, bail early
    if acc_col is None or speed_col is None:
        return per_su

    def per_unit(df_u):
        acc = df_u[acc_col]
        spd = df_u[speed_col]

        # accuracy rank: higher is better
        acc_norm = _rank01(acc)

        # speed rank: lower time is better, so use negative time
        inv_time_norm = _rank01(-spd)

        qmi01 = 0.5 * (acc_norm + inv_time_norm)
        qmi = 100.0 * qmi01

        out = df_u.copy()
        out["Quick Mastery Index (0-100)"] = qmi
        return out

    return per_su.groupby(unit_col, group_keys=False).apply(per_unit)

# -----------------------------
# Load
# -----------------------------
df = pd.read_csv(IN_CSV)

# -----------------------------
# Identify columns
# -----------------------------
col_unit = find_col(df, ["Problem Hierarchy", "Unit", "Problem Hierarchy Name"], required=True)
col_student = find_col(df, ["Anon Student Id", "Student", "Student Id"], required=True)
col_step = find_col(df, ["Step Name", "Step", "Step_Name"], required=True)
col_step_dur = find_col(df, ["Step Duration (sec)", "Step Duration Sec", "Step Duration", "Duration (sec)"], required=True)
col_corr_step_dur = find_col(df, ["Correct Step Duration (sec)", "Correct Step Duration Sec", "Correct Step Duration"], required=False)
col_cfa = find_col(df, ["Correct First Attempt", "First Attempt", "CorrectFirstAttempt"], required=False)
col_hint_count = find_col(df, ["Hint Count", "Hints", "Number Hints"], required=False)
col_incorrects = find_col(df, ["Incorrects", "Num Incorrects", "Incorrect Count"], required=False)
col_corrects = find_col(df, ["Corrects", "Num Corrects", "Correct Count"], required=False)

# -----------------------------
# Filter out the-goalnode
# -----------------------------
df = df[df[col_step].astype(str).str.lower() != "the-goalnode"].copy()

# -----------------------------
# Cast numerics
# -----------------------------
to_numeric_inplace(df, [col_step_dur, col_corr_step_dur, col_hint_count, col_incorrects, col_corrects])

if col_cfa is not None:
    df[col_cfa] = normalize_cfa_series(df[col_cfa])

# -----------------------------
# Per student x unit aggregation
# Use a robust agg that works across pandas versions
# -----------------------------
agg_spec = {
    col_step_dur: ["sum", "mean", "median", "count"]
}
if col_corr_step_dur is not None:
    agg_spec[col_corr_step_dur] = ["sum"]
if col_cfa is not None:
    agg_spec[col_cfa] = ["sum"]
if col_hint_count is not None:
    agg_spec[col_hint_count] = ["sum"]
if col_incorrects is not None:
    agg_spec[col_incorrects] = ["sum"]
if col_corrects is not None:
    agg_spec[col_corrects] = ["sum"]

per_su = df.groupby([col_student, col_unit], dropna=False).agg(agg_spec)

# Flatten MultiIndex columns to simple names
per_su.columns = ["%s__%s" % (a, b) for a, b in per_su.columns]
per_su = per_su.reset_index()

# Rename to friendly metric names
rename_map = {}
rename_map["%s__sum" % col_step_dur] = "total_step_time_sec"
rename_map["%s__mean" % col_step_dur] = "avg_step_time_sec"
rename_map["%s__median" % col_step_dur] = "median_step_time_sec"
rename_map["%s__count" % col_step_dur] = "n_steps"

if col_corr_step_dur is not None:
    rename_map["%s__sum" % col_corr_step_dur] = "correct_step_time_sec"
if col_cfa is not None:
    rename_map["%s__sum" % col_cfa] = "sum_cfa"
if col_hint_count is not None:
    rename_map["%s__sum" % col_hint_count] = "sum_hints"
if col_incorrects is not None:
    rename_map["%s__sum" % col_incorrects] = "sum_incorrects"
if col_corrects is not None:
    rename_map["%s__sum" % col_corrects] = "sum_corrects"

per_su = per_su.rename(columns=rename_map)

# -----------------------------
# Derived mastery metrics per student x unit
# -----------------------------
if "correct_step_time_sec" in per_su.columns:
    per_su["Percent Of Total Step Time Spent Doing Correct Steps"] = (
        100.0 * per_su["correct_step_time_sec"] / per_su["total_step_time_sec"]
    ).replace([np.inf, -np.inf], np.nan)
else:
    per_su["Percent Of Total Step Time Spent Doing Correct Steps"] = np.nan

if "sum_cfa" in per_su.columns:
    per_su["Percentage of Steps Correct First Time"] = 100.0 * per_su["sum_cfa"] / per_su["n_steps"]
else:
    per_su["Percentage of Steps Correct First Time"] = np.nan

per_su["Hints per Step"] = per_su["sum_hints"] / per_su["n_steps"] if "sum_hints" in per_su.columns else np.nan
per_su["Incorrects per Step"] = per_su["sum_incorrects"] / per_su["n_steps"] if "sum_incorrects" in per_su.columns else np.nan
per_su["Corrects per Step"] = per_su["sum_corrects"] / per_su["n_steps"] if "sum_corrects" in per_su.columns else np.nan

# Quick Mastery Index within each unit
per_su = compute_qmi_within_unit_robust(per_su, col_unit)

# -----------------------------
# Merge back to each row
# -----------------------------
cols_to_merge_back = [
    "Percent Of Total Step Time Spent Doing Correct Steps",
    "Percentage of Steps Correct First Time",
    "avg_step_time_sec",
    "median_step_time_sec",
    "Hints per Step",
    "Incorrects per Step",
    "Corrects per Step",
    "Quick Mastery Index (0-100)",
    "total_step_time_sec",
    "n_steps",
]

merge_df = per_su[[col_student, col_unit] + [c for c in cols_to_merge_back if c in per_su.columns]]
df_enriched = df.merge(merge_df, on=[col_student, col_unit], how="left")

# -----------------------------
# Per-unit averages across students
# -----------------------------
unit_means = {}
for c in [
    "Percent Of Total Step Time Spent Doing Correct Steps",
    "Percentage of Steps Correct First Time",
    "avg_step_time_sec",
    "median_step_time_sec",
    "Hints per Step",
    "Incorrects per Step",
    "Corrects per Step",
    "Quick Mastery Index (0-100)",
    "n_steps",
    "total_step_time_sec"
]:
    if c in per_su.columns:
        unit_means[c] = "mean"

unit_summary = (
    per_su.groupby(col_unit, dropna=False)
    .agg(unit_means)
    .rename(columns={
        "Percent Of Total Step Time Spent Doing Correct Steps": "Unit Mean: % Time on Correct Steps",
        "Percentage of Steps Correct First Time": "Unit Mean: % Correct First Attempt",
        "avg_step_time_sec": "Unit Mean: Avg Step Time (s)",
        "median_step_time_sec": "Unit Mean: Median Step Time (s)",
        "Hints per Step": "Unit Mean: Hints per Step",
        "Incorrects per Step": "Unit Mean: Incorrects per Step",
        "Corrects per Step": "Unit Mean: Corrects per Step",
        "Quick Mastery Index (0-100)": "Unit Mean: Quick Mastery Index",
        "n_steps": "Unit Mean: Steps per Student",
        "total_step_time_sec": "Unit Mean: Total Time per Student (s)"
    })
    .reset_index()
)

# -----------------------------
# Save outputs
# -----------------------------
#Path(OUT_ENRICHED_ROWS).parent.mkdir(parents=True, exist_ok=True)
#df_enriched.to_csv(OUT_ENRICHED_ROWS, index=False)
unit_summary.to_csv(OUT_UNIT_SUMMARY, index=False)

#print("Saved enriched rows to:", OUT_ENRICHED_ROWS)
print("Saved per-unit summary to:", OUT_UNIT_SUMMARY)
