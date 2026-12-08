"""compute_corrected_step_count_by_session.py

Fixes the "Step Count Session" bug found in generate_session_level_features.py on 2026-09-19:

    step_count = session_df.shape[1]   # BUG: number of COLUMNS in the sliced raw dataframe (a
                                        # constant, same for every session, every student), not the
                                        # number of ROWS (steps) in that session. Should have been
                                        # session_df.shape[0], matching how problem_count is computed
                                        # correctly two lines below via len(...unique()).

Rerunning generate_session_level_features.py from scratch is expensive (per-KC and per-class
computations over every session) and Brandon wants to avoid that. This script instead recomputes
ONLY the step count, directly from the raw step-transaction log, for each session ALREADY defined in
the existing session_level_step_data.csv -- it does not re-derive session boundaries from scratch, it
just counts, for each existing (student, session-start, session-end) window, how many raw step rows
that student has with a Step Start Time inside that window. That sidesteps re-implementing the
original (index-position-based) session-splitting logic and is robust to it.

Cheap by design: no per-session Python loop over the raw file, no per-KC/per-class computation --
just two column reads (usecols) and one groupby + per-session binary search.

## Inputs (edit paths below if your local layout differs)
- session_level_step_data.csv       -- existing, already-generated (only a few columns are read)
- ds613_student_step_All_Data_1884_2015_0817_114203.csv -- the raw step-transaction log

## Output
- corrected_step_count_by_session.csv -- one row per existing session: the join keys, the old
  (buggy, constant) step count, the corrected step count, and Problem Count Session for a sanity
  cross-check (corrected step count should always be >= problem count, since every problem has
  >=1 step).
- Console report: whether the old column really is constant, the distribution of the corrected
  counts, and how many sessions (if any) fail the >= problem-count sanity check.

This script does NOT touch or overwrite session_level_step_data.csv. Swapping the corrected column
into that file is a separate, second script (to run only after the numbers here have been checked).
"""
import numpy as np
import pandas as pd

SESSION_FEATURES_CSV = "data/processed/session_level_step_data.csv"
RAW_STEP_CSV = "data/raw/ds613_student_step_All_Data_1884_2015_0817_114203.csv"
OUTPUT_CSV = "data/processed/corrected_step_count_by_session.csv"

TIME_FORMAT = "%m/%d/%Y %H:%M"  # matches datetime.strftime(...) in generate_session_level_features.py


def LoadExistingSessions():
    df = pd.read_csv(
        SESSION_FEATURES_CSV,
        usecols=["Student Id", "Session Start Time", "Session End Time",
                 "Step Count Session", "Problem Count Session"],
    )
    df["Session Start Time"] = pd.to_datetime(df["Session Start Time"], format=TIME_FORMAT, errors="coerce")
    df["Session End Time"] = pd.to_datetime(df["Session End Time"], format=TIME_FORMAT, errors="coerce")
    n_bad = df["Session Start Time"].isna().sum() + df["Session End Time"].isna().sum()
    if n_bad:
        print(f"  WARNING: {n_bad} session start/end timestamps failed to parse with format "
              f"{TIME_FORMAT!r} -- check TIME_FORMAT matches the real file.")
    print(f"Loaded {len(df)} existing sessions from {SESSION_FEATURES_CSV}.")
    return df


def LoadRawStepStartTimes():
    df = pd.read_csv(RAW_STEP_CSV, usecols=["Anon Student Id", "Step Start Time"], low_memory=False)
    df["Step Start Time"] = pd.to_datetime(df["Step Start Time"], format=TIME_FORMAT, errors="coerce")
    n_bad = df["Step Start Time"].isna().sum()
    if n_bad:
        print(f"  WARNING: {n_bad} of {len(df)} raw step start times failed to parse -- these steps "
              f"will not be countable and will silently undercount whichever session they belong to.")
    df = df.dropna(subset=["Step Start Time"])
    print(f"Loaded {len(df)} raw step rows from {RAW_STEP_CSV}.")
    return df


def BuildPerStudentSortedArrays(raw_steps):
    """{Anon Student Id -> sorted numpy datetime64 array of that student's step start times}."""
    out = {}
    for student_id, g in raw_steps.groupby("Anon Student Id"):
        out[student_id] = np.sort(g["Step Start Time"].to_numpy())
    return out


def CountStepsPerSession(sessions, per_student_times):
    # NOTE (bug found 2026-09-19, fixed here): pandas' read_csv(usecols=...) returns columns in
    # their ON-DISK order, not the order listed in usecols -- and in the real file, "Student Id" is
    # nowhere near "Session Start Time"/"Session End Time" (it's appended near the end of each row
    # by generate_session_level_features.py, well after the per-session stat and per-KC columns).
    # The first version of this script accessed sessions.itertuples() fields positionally
    # (row._0/_1/_2), assuming they'd land in the usecols order -- they didn't, so row._0 was
    # actually "Session Start Time", not "Student Id", and every single lookup into
    # per_student_times silently missed, corrected count came back 0 for every session. Fixed by
    # pulling each column by NAME into its own array before looping, which is immune to on-disk
    # column order entirely.
    sessions = sessions.reset_index(drop=True)
    student_ids = sessions["Student Id"].to_numpy()
    starts = sessions["Session Start Time"].to_numpy()
    ends = sessions["Session End Time"].to_numpy()

    # NOTE: "Student Id" in session_level_step_data.csv is actually in the Anon-Student-Id
    # namespace (a known naming quirk of generate_session_level_features.py, confirmed against
    # join_session_level_step_data_with_surveys.py's own rename logic) -- so it joins directly
    # against the raw file's "Anon Student Id" column, no id-map translation needed here.
    corrected_counts = np.zeros(len(sessions), dtype=np.int64)
    missing_student = 0
    for i in range(len(sessions)):
        times = per_student_times.get(student_ids[i])
        if times is None:
            missing_student += 1
            continue
        lo = np.searchsorted(times, starts[i], side="left")
        hi = np.searchsorted(times, ends[i], side="right")
        corrected_counts[i] = hi - lo
    if missing_student:
        print(f"  WARNING: {missing_student} sessions had a Student Id with no matching raw step "
              f"rows at all (id-namespace mismatch?) -- corrected count set to 0 for these.")
    return corrected_counts


def main():
    sessions = LoadExistingSessions()
    raw_steps = LoadRawStepStartTimes()
    per_student_times = BuildPerStudentSortedArrays(raw_steps)

    sessions = sessions.rename(columns={
        "Step Count Session": "Step Count Session (Original Buggy)",
    })
    sessions["Step Count Session (Corrected)"] = CountStepsPerSession(sessions, per_student_times)

    # --- Sanity checks ---
    n_unique_old = sessions["Step Count Session (Original Buggy)"].nunique()
    print(f"\nOld 'Step Count Session' has {n_unique_old} unique value(s) across {len(sessions)} "
          f"sessions" + (" -- confirms it's a constant (the bug)." if n_unique_old == 1 else
                          " -- NOT constant, which is unexpected; re-check the bug theory before trusting this fix."))

    zero_count = (sessions["Step Count Session (Corrected)"] == 0).sum()
    print(f"Sessions with corrected step count == 0: {zero_count} "
          f"({'fine if genuinely tiny/edge sessions' if zero_count else 'none, good'}).")

    below_problem_count = (
        sessions["Step Count Session (Corrected)"] < sessions["Problem Count Session"]
    ).sum()
    print(f"Sessions where corrected step count < problem count (should be essentially impossible, "
          f"since every problem has >=1 step): {below_problem_count} of {len(sessions)}.")

    desc = sessions["Step Count Session (Corrected)"].describe()
    print("\nCorrected 'Step Count Session' distribution:")
    print(desc.to_string())

    sessions.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {OUTPUT_CSV} ({len(sessions)} rows). Send this back for review before swapping "
          f"it into session_level_step_data.csv.")


if __name__ == "__main__":
    main()
