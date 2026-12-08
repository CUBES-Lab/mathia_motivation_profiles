"""swap_step_count_into_session_features.py

Second step of the Step-Count-Session fix. Run this ONLY after `corrected_step_count_by_session.csv`
(produced by compute_corrected_step_count_by_session.py) has been reviewed and looks right.

Loads the full session_level_step_data.csv (all ~16,840 columns), replaces the broken
"Step Count Session" column with the corrected value from corrected_step_count_by_session.csv, keeps
the old constant column around as "Step Count Session (Original Buggy)" for the audit trail, and
writes the result to a NEW file -- it does not overwrite the original session_level_step_data.csv.

## Why this isn't a key-based merge (2026-09-19)
The first version of this script joined on Student Id + Session Start Time + Session End Time via
pd.merge(..., validate="one_to_one"), and it crashed on Brandon's real file: 5 sessions (10 rows) are
EXACT duplicates in session_level_step_data.csv itself -- same student, same start time, same end
time, same problem count -- a pre-existing data artifact in that file, not something either script
caused. A key-based merge can't disambiguate those (and doing it anyway with validate relaxed would
silently produce a many-to-many cartesian product on those rows, multiplying them).

Since compute_corrected_step_count_by_session.py reads session_level_step_data.csv in native row
order and writes corrected_step_count_by_session.csv in that same order (no sorting, no
groupby-reordering anywhere in that script), row i of one file corresponds to row i of the other as
long as the underlying session_level_step_data.csv hasn't changed between the two runs. This script
uses THAT instead of a key join -- a straight positional (row-index) alignment -- which sidesteps the
duplicate-key problem entirely, since each duplicate row gets its own correctly-positioned corrected
value rather than being merged against every duplicate on the other side.

Positional alignment is only as safe as the assumption that both files are in the same row order, so
before trusting it, this script verifies row-by-row that the key columns actually match at every
position (Student Id, Session Start Time, Session End Time, Problem Count Session) -- if they don't
line up (e.g. because session_level_step_data.csv was regenerated or re-sorted in between the two
script runs), it stops with a clear error instead of silently producing a misaligned file.

After this runs, RQ3 scripts should point their TRACE_CSV constant at the new fixed file if you want
"Step Count Session" (and its mean/std/min/max/trend functionals) to carry real information going
forward.
"""
import sys

import pandas as pd

SESSION_FEATURES_CSV = "data/processed/session_level_step_data.csv"
CORRECTED_CSV = "data/processed/corrected_step_count_by_session.csv"
OUTPUT_CSV = "data/processed/session_level_step_data_step_count_fixed.csv"

# Columns to cross-check position-by-position before trusting positional alignment. Session Start/End
# Time and Problem Count Session are all present, unambiguous, and cheap to compare in both files.
CHECK_KEYS = ["Student Id", "Session Start Time", "Session End Time", "Problem Count Session"]


def NormalizedTimestamps(df):
    df = df.copy()
    df["Session Start Time"] = pd.to_datetime(df["Session Start Time"])
    df["Session End Time"] = pd.to_datetime(df["Session End Time"])
    return df


def main():
    full = pd.read_csv(SESSION_FEATURES_CSV, low_memory=False)
    corrected = pd.read_csv(
        CORRECTED_CSV,
        usecols=CHECK_KEYS + ["Step Count Session (Corrected)"],
    )
    print(f"Loaded full session feature file: {full.shape[0]} rows, {full.shape[1]} columns.")
    print(f"Loaded corrected step counts: {len(corrected)} rows.")

    if len(full) != len(corrected):
        sys.exit(
            f"ERROR: row counts differ ({len(full)} vs {len(corrected)}). These two files no longer "
            f"correspond row-for-row -- most likely session_level_step_data.csv was regenerated or "
            f"edited after corrected_step_count_by_session.csv was produced. Re-run "
            f"compute_corrected_step_count_by_session.py against the CURRENT session_level_step_data.csv "
            f"before swapping."
        )

    full_norm = NormalizedTimestamps(full)
    corrected_norm = NormalizedTimestamps(corrected)

    n_dupe_key_rows = full_norm.duplicated(
        subset=["Student Id", "Session Start Time", "Session End Time"], keep=False
    ).sum()
    if n_dupe_key_rows:
        print(f"  Note: {n_dupe_key_rows} rows share a (Student Id, Session Start Time, Session End "
              f"Time) key with at least one other row -- a pre-existing duplicate in "
              f"session_level_step_data.csv, not introduced by this fix. Handled correctly by "
              f"positional alignment (checked below), which doesn't rely on these keys being unique.")

    mismatches = 0
    for col in CHECK_KEYS:
        bad = (full_norm[col].to_numpy() != corrected_norm[col].to_numpy())
        n_bad = bad.sum()
        if n_bad:
            mismatches += n_bad
            first_bad_idx = bad.nonzero()[0][0]
            print(f"  ERROR: column {col!r} disagrees at {n_bad} row position(s) between the two "
                  f"files (first at row {first_bad_idx}: "
                  f"{full_norm[col].iloc[first_bad_idx]!r} vs {corrected_norm[col].iloc[first_bad_idx]!r}).")
    if mismatches:
        sys.exit(
            "ERROR: positional alignment check failed (see above) -- refusing to swap in the "
            "corrected column, since row order between the two files doesn't actually match. Do not "
            "trust an output produced by forcing this through."
        )
    print("Row-by-row alignment check passed: every row's Student Id / Session Start Time / "
          "Session End Time / Problem Count Session matches between the two files at the same "
          "position. Safe to align positionally.")

    full = full.rename(columns={"Step Count Session": "Step Count Session (Original Buggy)"})
    full["Step Count Session"] = corrected["Step Count Session (Corrected)"].to_numpy()

    full.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {OUTPUT_CSV} ({full.shape[0]} rows, {full.shape[1]} columns). "
          f"Original file untouched.")


if __name__ == "__main__":
    main()
