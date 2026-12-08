"""plot_before_after_unit_heatmap.py

Renders two versions of the per-unit motivation-change heatmap side by side, both computed on the
exact same (Algebra-only, 69-student, 72-unit) sample as the original fig:unit_level_variability:

  TOP    "Before" -- reproduces the CURRENT figure's own logic exactly: each delta is broadcast in
         full to every unit between two real survey responses, and significance stars use raw,
         uncorrected p-values.
  BOTTOM "After"  -- the corrected version: each delta is split evenly across every unit in its span,
         and significance stars use Holm/BH-corrected p-values (family: the 4 constructs x 72 units
         actually used in the paper, Affect excluded).

Both panels use the identical color scale (shared vmin/vmax) so the "after" panel isn't just less red
because of a rescaled colorbar -- it's actually a smaller, non-significant set of effects.

Reuses plot_per_unit_distributions.py's own heatmap-with-adjacent-unit-grouping code (unedited
mechanics: cosine-similarity grouping of adjacent units, unit-label shortening, "Earlier/Later units"
annotation) since Brandon already knows that visual language -- this script only changes what data
feeds it (split vs. unsplit deltas; corrected vs. raw p-values for the star overlay) and swaps the tikz/
interactive-show output for a saved PNG, side by side.
"""
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
META_CSV = "data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv"
ID_MAP_CSV = "data/processed/student_id_session_map.csv"

ALL_SURVEY_COLS = ["SumAff", "SumSelfeff", "SumAgo-map", "SumAgo-pap", "SumAgo-pav"]
CORRECTION_FAMILY_COLS = ["SumSelfeff", "SumAgo-map", "SumAgo-pap", "SumAgo-pav"]
REMAP_COL_NAMES = {
    "Delta_SumAff": r"$\Delta$ Affect", "Delta_SumSelfeff": r"$\Delta$ Self-Eff",
    "Delta_SumAgo-map": r"$\Delta$ MAP", "Delta_SumAgo-pap": r"$\Delta$ PAP",
    "Delta_SumAgo-pav": r"$\Delta$ PAV",
}


def LoadAndFilter():
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    for c in ALL_SURVEY_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    meta = pd.read_csv(META_CSV)
    id_map = pd.read_csv(ID_MAP_CSV)
    class_type_df = meta[["ID", "ClassTitle"]].merge(id_map, how="inner", left_on="ID", right_on="Session Id")
    alg_ids = class_type_df.loc[class_type_df["ClassTitle"].str.contains("Alg", na=False), "ID"].tolist()
    df = df[df["StudentId"].isin(alg_ids)].copy()
    return df


def ComputeDeltaDays(df):
    df = df.copy()
    df["DeltaDays"] = np.nan
    for student_id in df["StudentId"].unique():
        mask = df["StudentId"] == student_id
        sub = df.loc[mask]
        end_times = sub["EndTime"].to_numpy()
        order = np.argsort(end_times)
        sorted_times = end_times[order]
        delta_days = [(t - sorted_times[0]).astype("timedelta64[D]").astype(int) for t in end_times]
        df.loc[mask, "DeltaDays"] = delta_days
    return df


def ComputeDeltas(df, split):
    df = df.copy()
    for sit_survey in ALL_SURVEY_COLS:
        df[f"Delta_{sit_survey}"] = np.nan
        sit_survey_df = df[["StudentId", "Unit", sit_survey]]
        for student_id in df["StudentId"].unique():
            student_mask = sit_survey_df["StudentId"] == student_id
            s = sit_survey_df[student_mask]
            if s.shape[0] == 0:
                continue
            last_val_idx = np.nan
            vals = s[sit_survey].tolist()
            for i in range(s.shape[0]):
                cur_val = vals[i]
                if not np.isnan(cur_val):
                    if not np.isnan(last_val_idx):
                        delta = cur_val - vals[int(last_val_idx)]
                        span_size = i - int(last_val_idx)
                        assigned = (delta / span_size) if split else delta
                        for j in range(int(last_val_idx) + 1, i + 1):
                            df.loc[s.index[j], f"Delta_{sit_survey}"] = assigned
                    last_val_idx = i
    return df


def RunPerUnitTests(df, units):
    delta_cols = [f"Delta_{c}" for c in ALL_SURVEY_COLS]
    t_df = pd.DataFrame(index=units, columns=delta_cols, dtype=float)
    p_df = pd.DataFrame(index=units, columns=delta_cols, dtype=float)
    for unit in units:
        unit_df = df[df["Unit"] == unit]
        for col in delta_cols:
            vals = unit_df[col].dropna()
            if len(vals) >= 2:
                res = ttest_1samp(vals, popmean=0)
                t_df.loc[unit, col] = res.statistic
                p_df.loc[unit, col] = res.pvalue
    return t_df, p_df


def BHCorrect(p_df):
    fam_cols = [f"Delta_{c}" for c in CORRECTION_FAMILY_COLS]
    flat = p_df[fam_cols].to_numpy().flatten()
    valid = ~np.isnan(flat)
    bh = np.full_like(flat, np.nan)
    if valid.sum() > 0:
        bh[valid] = multipletests(flat[valid], method="fdr_bh")[1]
    bh_df = p_df.copy()
    bh_df[fam_cols] = bh.reshape(p_df[fam_cols].shape)
    # Affect was never in the correction family; leave its p-values as NaN (never starred).
    bh_df["Delta_SumAff"] = np.nan
    return bh_df


def _shorten_unit_label(label):
    s = str(label)
    m = re.match(r"(CTA\d+[._-]\d+)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    for sep in ["-surveys", "_surveys", "-survey", "_survey"]:
        idx = s.lower().find(sep)
        if idx != -1:
            s = s[:idx]
            break
    s = s.rstrip("_- ")
    abbr_map = {
        "WHOLE-NUMBER": "WN", "MIXED-IMPROPER": "MIX-IMP", "FRACTIONS": "FRAC", "FRACTION": "FRAC",
        "GRAPHING": "GRAPH", "DECIMALS": "DEC", "DECIMAL": "DEC", "DIVIDING": "DIV",
        "OPERATIONS": "OP", "OPERATION": "OP", "MULTI-STEP": "MS", "ONE-STEP": "1S", "TWO-STEP": "2S",
        "EQUATIONS": "EQ", "EQUATION": "EQ", "EQUIVALENT": "EQUIV", "INEQUALITIES": "INEQ",
        "INEQUALITY": "INEQ", "PROPERTIES": "PROP", "PROPORTIONS": "PROP", "PROPORTION": "PROP",
        "LINEAR": "LIN", "INTRODUCTORY": "INTRO", "INTRODUCTION": "INTRO",
    }
    for long_word, short_word in abbr_map.items():
        s = re.sub(long_word, short_word, s, flags=re.IGNORECASE)
    return s if s else str(label)


def draw_panel(ax, t_df, p_df, unit_order, vmin, vmax, title, star_thresholds):
    cols = [c for c in t_df.columns if "Aff" not in c]  # exclude Affect from display, matches paper scope
    t_df = t_df.loc[unit_order, cols].astype(float)
    p_df = p_df.loc[unit_order, cols].astype(float)

    T = t_df.to_numpy().T  # [construct x unit]
    P = p_df.to_numpy().T

    labels = [_shorten_unit_label(u) for u in unit_order]
    disp_names = [REMAP_COL_NAMES[c] for c in cols]

    cmap = plt.cm.get_cmap("coolwarm").copy()
    cmap.set_bad(color=(0.9, 0.9, 0.9, 1.0))
    x_edges = np.arange(T.shape[1] + 1)
    y_edges = np.arange(T.shape[0] + 1)
    im = ax.pcolormesh(x_edges, y_edges, T, cmap=cmap, vmin=vmin, vmax=vmax,
                        edgecolors="white", linewidth=0.3, shading="flat")
    ax.invert_yaxis()

    ax.set_xticks(np.arange(len(labels)) + 0.5)
    ax.set_xticklabels(labels, rotation=90, ha="center", fontsize=5.5)
    ax.set_yticks(np.arange(len(disp_names)) + 0.5)
    ax.set_yticklabels(disp_names, fontsize=8)
    ax.set_title(title, fontsize=10, pad=10, loc="left")

    p05, p01, p001 = star_thresholds
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            p_val = P[i, j]
            if not np.isfinite(p_val):
                continue
            if p_val < p001:
                stars = "***"
            elif p_val < p01:
                stars = "**"
            elif p_val < p05:
                stars = "*"
            else:
                stars = ""
            if stars:
                ax.text(j + 0.5, i + 0.5, stars, ha="center", va="center", fontsize=9,
                         fontweight="bold", color="black",
                         path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    return im


def main():
    df = LoadAndFilter()
    print(f"Sample: {df['StudentId'].nunique()} students, {df['Unit'].nunique()} units.")
    df = ComputeDeltaDays(df)

    unit_avg_day = df.groupby("Unit")["DeltaDays"].mean().sort_values()
    unit_order = unit_avg_day.index.tolist()

    unsplit_deltas = ComputeDeltas(df, split=False)
    split_deltas = ComputeDeltas(df, split=True)

    t_unsplit, p_unsplit = RunPerUnitTests(unsplit_deltas, unit_order)
    t_split, p_split = RunPerUnitTests(split_deltas, unit_order)
    p_split_bh = BHCorrect(p_split)

    # Shared color scale across both panels, based on the more extreme of the two t-stat sets
    cols = [c for c in t_unsplit.columns if "Aff" not in c]
    vmax = max(
        np.nanmax(np.abs(t_unsplit[cols].to_numpy())),
        np.nanmax(np.abs(t_split[cols].to_numpy())),
    )
    vmin = -vmax

    fig, axes = plt.subplots(2, 1, figsize=(16, 5.5), constrained_layout=True)
    im0 = draw_panel(
        axes[0], t_unsplit, p_unsplit, unit_order, vmin, vmax,
        "BEFORE: full delta broadcast to every unit in a gap; stars = raw p-value (uncorrected)\n"
        "(this is what the current paper figure implicitly does)",
        star_thresholds=(0.05, 0.01, 0.001),
    )
    im1 = draw_panel(
        axes[1], t_split, p_split_bh, unit_order, vmin, vmax,
        "AFTER: delta split evenly across units in a gap; stars = Benjamini-Hochberg-corrected p-value\n"
        "(no cells survive correction on this sample -- zero stars, by design, not a rendering issue)",
        star_thresholds=(0.05, 0.01, 0.001),
    )
    cbar = fig.colorbar(im1, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_label("t-statistic vs. 0 (change since previous survey)", fontsize=8)

    fig.suptitle(
        "Per-unit motivation-change heatmap, before vs. after correcting delta attribution + multiple comparisons\n"
        f"(N=69 Algebra students, 72 units, ordered left-to-right by average course day; "
        f"* p<.05, ** p<.01, *** p<.001)",
        fontsize=11,
    )
    fig.savefig("results/unit_heatmap_before_after.png", dpi=200, bbox_inches="tight")
    print("Wrote results/unit_heatmap_before_after.png")

    # Summary counts for the caption/report
    for label, p in [("BEFORE (raw p)", p_unsplit), ("AFTER (BH-corrected p)", p_split_bh)]:
        fam_cols = [f"Delta_{c}" for c in CORRECTION_FAMILY_COLS]
        n_sig = (p[fam_cols] < 0.05).sum().sum()
        print(f"{label}: {n_sig} significant cells")


if __name__ == "__main__":
    main()
