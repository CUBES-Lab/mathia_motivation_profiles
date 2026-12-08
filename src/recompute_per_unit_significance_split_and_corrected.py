"""recompute_per_unit_significance_split_and_corrected.py

Redoes the per-unit motivation-change t-tests behind the paper's fig:unit_level_variability
(plot_per_unit_distributions.py) with two fixes Brandon asked for on 2026-09-19:

1. **Split, not broadcast, the delta across a multi-unit gap.** The original script assigns the
   FULL observed change (between a student's two nearest non-missing survey responses for a
   construct) to EVERY unit in between, including units that structurally never even ask about that
   construct. Empirically (checked directly against the real file), ~84-90% of all real transitions
   span exactly 2 units, because the instrument alternates two survey types unit-to-unit ("...surveys-a"
   asks Affect + Self-Efficacy, "...surveys-b" asks the three achievement-goal dimensions, strictly
   alternating) -- so almost every SumSelfeff/SumAff delta gets counted a second time against the
   immediately-preceding achievement-goal-only unit, and vice versa. Per Brandon's explicit call: don't
   restrict to the rare (~6-10%) single-unit-span transitions (that discards almost all the data and
   isn't necessary for an illustrative "roughly how do units affect things" claim); instead split each
   delta evenly across every unit in its span (delta / span_size), so a 2-unit-span transition
   contributes half its magnitude to each of the two units instead of the full magnitude to both. This
   directly addresses Brandon's concern that the unsplit version "overinflates" the estimates.
2. **Multiple-comparison correction** (Holm and BH) across the full unit x construct grid, which the
   original script/figure never applied -- flagged twice earlier in this project and still outstanding.

Runs BOTH the original (unsplit) and the corrected (split) delta computation side by side, each with
and without correction, so the practical impact of each fix is directly visible rather than assumed.

## Sample
Matches the original figure's sample exactly: restricted to students in Algebra classes only
(do_filter_by_alg_students=True in plot_per_unit_distributions.py), via the same join against
CognitiveTutorData2011-12_CarvalhoExport.csv and student_id_session_map.csv that script uses.

## Scope
Affect (SumAff) is computed for completeness (it's structurally paired with SelfEff in the same "a"
survey) but excluded from the multiple-comparison correction family and the headline results, matching
this project's established scope of the four motivational dimensions actually used in the paper
(SelfEff, MAP, PAP, PAV) -- Affect was already excluded from the paper's main analyses per lak_2026.tex.
"""
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from statsmodels.stats.multitest import multipletests

SURVEY_XLSX = "data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx"
META_CSV = "data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv"
ID_MAP_CSV = "data/processed/student_id_session_map.csv"

ALL_SURVEY_COLS = ["SumAff", "SumSelfeff", "SumAgo-map", "SumAgo-pap", "SumAgo-pav"]
CORRECTION_FAMILY_COLS = ["SumSelfeff", "SumAgo-map", "SumAgo-pap", "SumAgo-pav"]  # Affect excluded
DISPLAY_NAMES = {
    "SumAff": "Affect", "SumSelfeff": "SelfEff", "SumAgo-map": "MAP",
    "SumAgo-pap": "PAP", "SumAgo-pav": "PAV",
}


def LoadSurveyData():
    df = pd.read_excel(SURVEY_XLSX)
    df = df.replace(".", np.nan)
    for c in ALL_SURVEY_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def ComputeDeltas(df, split):
    """Mirrors PlotPerUnitDistributions()'s delta-assignment loop exactly, except: when split=True,
    each delta is divided by the number of rows (units) it's assigned to (its "span"), instead of the
    full delta being written into every row in the span."""
    df = df.copy()
    student_ids = df["StudentId"].unique()

    for sit_survey in ALL_SURVEY_COLS:
        df[f"Delta_{sit_survey}"] = np.nan
        sit_survey_df = df[["StudentId", "Unit", sit_survey]]
        for student_id in student_ids:
            student_mask = sit_survey_df["StudentId"] == student_id
            student_sit_survey_df = sit_survey_df[student_mask]
            if student_sit_survey_df.shape[0] == 0:
                continue

            last_val_idx = np.nan
            vals = student_sit_survey_df[sit_survey].tolist()
            for i in range(student_sit_survey_df.shape[0]):
                cur_val = vals[i]
                if not np.isnan(cur_val):
                    if not np.isnan(last_val_idx):
                        delta = cur_val - vals[int(last_val_idx)]
                        span_size = i - int(last_val_idx)
                        assigned_value = (delta / span_size) if split else delta
                        for j in range(int(last_val_idx) + 1, i + 1):
                            df.loc[student_sit_survey_df.index[j], f"Delta_{sit_survey}"] = assigned_value
                    last_val_idx = i
    return df


def RunPerUnitTests(df):
    """One-sample t-test per (unit, construct) against 0. Returns t_df, p_df, n_df (units x constructs)."""
    units = df["Unit"].dropna().unique().tolist()
    delta_cols = [f"Delta_{c}" for c in ALL_SURVEY_COLS]

    t_df = pd.DataFrame(index=units, columns=ALL_SURVEY_COLS, dtype=float)
    p_df = pd.DataFrame(index=units, columns=ALL_SURVEY_COLS, dtype=float)
    n_df = pd.DataFrame(index=units, columns=ALL_SURVEY_COLS, dtype=float)

    for unit in units:
        unit_df = df[df["Unit"] == unit]
        for c in ALL_SURVEY_COLS:
            vals = unit_df[f"Delta_{c}"].dropna()
            n_df.loc[unit, c] = len(vals)
            if len(vals) >= 2:
                res = ttest_1samp(vals, popmean=0)
                t_df.loc[unit, c] = res.statistic
                p_df.loc[unit, c] = res.pvalue
    return t_df, p_df, n_df


def ApplyCorrection(p_df):
    """Holm and BH correction across the CORRECTION_FAMILY_COLS grid only (Affect excluded)."""
    family_p = p_df[CORRECTION_FAMILY_COLS].to_numpy().flatten()
    valid_mask = ~np.isnan(family_p)

    holm_p = np.full_like(family_p, np.nan)
    bh_p = np.full_like(family_p, np.nan)
    if valid_mask.sum() > 0:
        holm_p[valid_mask] = multipletests(family_p[valid_mask], method="holm")[1]
        bh_p[valid_mask] = multipletests(family_p[valid_mask], method="fdr_bh")[1]

    holm_df = pd.DataFrame(
        holm_p.reshape(p_df[CORRECTION_FAMILY_COLS].shape),
        index=p_df.index, columns=CORRECTION_FAMILY_COLS,
    )
    bh_df = pd.DataFrame(
        bh_p.reshape(p_df[CORRECTION_FAMILY_COLS].shape),
        index=p_df.index, columns=CORRECTION_FAMILY_COLS,
    )
    return holm_df, bh_df


def SummarizeVersion(label, t_df, p_df, holm_df, bh_df):
    n_tests = p_df[CORRECTION_FAMILY_COLS].notna().sum().sum()
    n_raw_sig = (p_df[CORRECTION_FAMILY_COLS] < 0.05).sum().sum()
    n_holm_sig = (holm_df < 0.05).sum().sum()
    n_bh_sig = (bh_df < 0.05).sum().sum()
    print(f"\n=== {label} ===")
    print(f"  Tests run (unit x construct, {CORRECTION_FAMILY_COLS}): {n_tests}")
    print(f"  Raw p < .05:                 {n_raw_sig} ({100*n_raw_sig/n_tests:.1f}%)")
    print(f"  Holm-corrected p < .05:      {n_holm_sig} ({100*n_holm_sig/n_tests:.1f}%)")
    print(f"  BH-corrected p < .05:        {n_bh_sig} ({100*n_bh_sig/n_tests:.1f}%)")

    print(f"  Per-construct raw-significant counts:")
    for c in CORRECTION_FAMILY_COLS:
        print(f"    {DISPLAY_NAMES[c]:8s}: raw={int((p_df[c] < 0.05).sum())}, "
              f"holm={int((holm_df[c] < 0.05).sum())}, bh={int((bh_df[c] < 0.05).sum())}")


def FilterToAlgebraStudents(df):
    """Replicates plot_per_unit_distributions.py's do_filter_by_alg_students=True filter exactly, so
    this uses the same sample as the original figure."""
    meta = pd.read_csv(META_CSV)
    id_map = pd.read_csv(ID_MAP_CSV)
    class_type_df = meta[["ID", "ClassTitle"]].merge(
        id_map, how="inner", left_on="ID", right_on="Session Id"
    )
    alg_ids = class_type_df.loc[
        class_type_df["ClassTitle"].str.contains("Alg", na=False), "ID"
    ].tolist()
    before_n = df["StudentId"].nunique()
    df = df[df["StudentId"].isin(alg_ids)].copy()
    after_n = df["StudentId"].nunique()
    print(f"Algebra-class filter: {before_n} -> {after_n} students.")
    return df


def main():
    df = LoadSurveyData()
    df = FilterToAlgebraStudents(df)
    print(f"After filtering: {len(df)} rows, {df['StudentId'].nunique()} students, "
          f"{df['Unit'].nunique()} distinct units. (Matches original figure's Algebra-only sample.)")

    results = {}
    for split, label in [(False, "UNSPLIT (original, full delta broadcast to every unit in a gap)"),
                          (True, "SPLIT (delta divided evenly across every unit in a gap)")]:
        deltas = ComputeDeltas(df, split=split)
        t_df, p_df, n_df = RunPerUnitTests(deltas)
        holm_df, bh_df = ApplyCorrection(p_df)
        SummarizeVersion(label, t_df, p_df, holm_df, bh_df)
        results[split] = dict(t=t_df, p=p_df, n=n_df, holm=holm_df, bh=bh_df)

        suffix = "split" if split else "unsplit"
        t_df.to_csv(f"results/unit_survey_t_stats_{suffix}.csv")
        p_df.to_csv(f"results/unit_survey_p_stats_{suffix}.csv")
        holm_df.to_csv(f"results/unit_survey_holm_p_{suffix}.csv")
        bh_df.to_csv(f"results/unit_survey_bh_p_{suffix}.csv")
        n_df.to_csv(f"results/unit_survey_n_{suffix}.csv")

    # --- The headline: which (unit, construct) cells survive the FULL fix (split + BH-corrected)? ---
    split_bh = results[True]["bh"]
    split_t = results[True]["t"]
    split_n = results[True]["n"]
    survivors = []
    for unit in split_bh.index:
        for c in CORRECTION_FAMILY_COLS:
            bhp = split_bh.loc[unit, c]
            if pd.notna(bhp) and bhp < 0.05:
                survivors.append({
                    "Unit": unit, "Construct": DISPLAY_NAMES[c],
                    "t": split_t.loc[unit, c], "BH_p": bhp, "N": int(split_n.loc[unit, c]),
                })
    survivors_df = pd.DataFrame(survivors).sort_values("BH_p") if survivors else pd.DataFrame(
        columns=["Unit", "Construct", "t", "BH_p", "N"])
    survivors_df.to_csv("results/units_surviving_split_and_bh_corrected.csv", index=False)

    print(f"\n=== Units surviving BOTH fixes (split delta + BH correction): {len(survivors_df)} ===")
    if len(survivors_df):
        print(survivors_df.to_string(index=False))
    else:
        print("  None.")


if __name__ == "__main__":
    main()
