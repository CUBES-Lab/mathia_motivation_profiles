"""export_sumscore_survey_trajectories_by_day.py

Raw-sum-score sibling to `export_raw_survey_trajectories_for_gmm.py`, built to revisit the day-indexed
growth-curve + hierarchical clustering line of inquiry (`fit_growth_params_hierarchical_clusters.R`)
now that raw summed scores are the agreed primary measure (see
`cfa-latent-score-alignment-bug-findings.md` and `rq1-raw-score-reconciliation-findings.md`).

Despite its name, `export_raw_survey_trajectories_for_gmm.py`'s "raw" refers to "unimputed,
irregularly-spaced observations" (as opposed to LOCF-on-a-grid) -- the actual VALUES it writes
(`SelfEff_latent`, `AGT_latent_map/pap/pav`) are the CFA-derived latent scores, attached via a
per-occasion positional merge now confirmed to be broken for ~97% of students. This script keeps
every other design decision identical (same day-indexing, same Classroom/CourseType attachment, same
FinalMath direct join) but drops that merge entirely and uses each occasion's raw summed item score
(SumSelfeff, SumAgo-map, SumAgo-pap, SumAgo-pav) directly -- no cross-file positional alignment of any
kind, so there's no equivalent alignment risk to check.

Output columns (one row per observed survey occasion per student):
    StudentId, EndTime, delta_days, SumSelfeff, SumAgo-map, SumAgo-pap, SumAgo-pav, Unit, CourseType,
    Classroom, ClassTitleRaw, FinalMath
"""
import os
import re

import numpy as np
import pandas as pd

_EXPRESSION_SUFFIX_RE = re.compile(r'\s*-\s*Expression\b.*$', flags=re.IGNORECASE)


def NormalizeClassroom(class_title):
    """Copied verbatim from export_raw_survey_trajectories_for_gmm.py -- collapses a raw ClassTitle
    down to its base course name, merging same-course rows that only differ by curriculum
    unit/expression number. Blank/whitespace-only/non-string titles become NaN."""
    if not isinstance(class_title, str):
        return np.nan
    title = class_title.strip()
    if not title:
        return np.nan
    title = _EXPRESSION_SUFFIX_RE.sub('', title).strip()
    return title if title else np.nan


survey_file_path = 'data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx'
performance_file_path = 'data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv'

out_csv_path = 'data/processed/sumscore_survey_trajectories_by_day.csv'

sit_survey_cols = ['SumSelfeff', 'SumAgo-map', 'SumAgo-pap', 'SumAgo-pav']


def BuildRawTrajectoryRows(survey_df, student_ids):
    """For each student, sort real survey occasions by EndTime, compute delta_days relative to that
    student's own first survey, and keep one row per occasion. No forward fill, no fixed grid --
    identical logic to export_raw_survey_trajectories_for_gmm.py's version of this function, only the
    value columns differ (raw sums here, CFA latents there)."""
    rows = []
    delta_days_dist = []

    for student_id in student_ids:
        student_df = survey_df[survey_df['StudentId'] == student_id].copy()
        if student_df.shape[0] == 0:
            continue

        student_df['EndTime'] = pd.to_datetime(student_df['EndTime'])

        student_df_units = student_df[['EndTime', 'Unit']].replace('.', np.nan).dropna(subset=['EndTime'])
        units_by_endtime = (student_df_units
                             .dropna(subset=['Unit'])
                             .groupby('EndTime')['Unit']
                             .apply(lambda s: ';'.join(pd.unique(s.astype(str))))
                             .to_dict())

        student_df = student_df.replace('.', np.nan)
        student_df[sit_survey_cols] = student_df[sit_survey_cols].apply(pd.to_numeric, errors='coerce')
        student_df = (student_df[['EndTime'] + sit_survey_cols]
                      .groupby('EndTime')
                      .agg(np.nanmean)
                      .reset_index()
                      .sort_values('EndTime'))

        student_df = student_df.dropna(subset=sit_survey_cols, how='all')
        if student_df.shape[0] == 0:
            continue

        end_times = student_df['EndTime'].to_numpy()
        first_time = end_times[0]
        delta_days = [(pd.Timestamp(t) - pd.Timestamp(first_time)).days for t in end_times]
        delta_days_dist.extend(delta_days)

        for i, end_time in enumerate(end_times):
            row = {
                'StudentId': student_id,
                'EndTime': pd.Timestamp(end_time),
                'delta_days': delta_days[i],
                'Unit': units_by_endtime.get(pd.Timestamp(end_time), ''),
            }
            for col in sit_survey_cols:
                row[col] = student_df.iloc[i][col]
            rows.append(row)

    n_students = len(set(r['StudentId'] for r in rows)) if rows else 0
    print(f"Built {len(rows)} raw (day, score) observations across {n_students} students.")
    return pd.DataFrame(rows), delta_days_dist


def AttachCourseTypeAndGrade(traj_df, grade_df):
    """Copied logic from export_raw_survey_trajectories_for_gmm.py -- direct StudentId/ID join
    against the performance file (confirmed elsewhere in this project to be a clean, unrestricted
    join: both use the same stu_XXXXXX ID space, no crosswalk needed)."""
    class_type_df = grade_df[['ID', 'ClassTitle']].copy()

    def classify(title):
        if not isinstance(title, str):
            return 'Unknown'
        if 'Alg' in title:
            return 'Algebra'
        if 'Geom' in title:
            return 'Geometry'
        return 'Other'

    class_type_df['CourseType'] = class_type_df['ClassTitle'].apply(classify)
    class_type_df['Classroom'] = class_type_df['ClassTitle'].apply(NormalizeClassroom)
    class_type_df = class_type_df.rename(columns={'ClassTitle': 'ClassTitleRaw'})

    traj_df = traj_df.merge(class_type_df[['ID', 'CourseType', 'Classroom', 'ClassTitleRaw']], left_on='StudentId', right_on='ID', how='left')
    traj_df = traj_df.drop(columns=['ID'])

    grades = grade_df[['ID', 'FinalMath']].copy()
    grades['FinalMath'] = grades['FinalMath'].replace([' ', '999'], np.nan)
    grades['FinalMath'] = pd.to_numeric(grades['FinalMath'], errors='coerce')
    traj_df = traj_df.merge(grades, left_on='StudentId', right_on='ID', how='left')
    traj_df = traj_df.drop(columns=['ID'])

    n_students_per_course = (
        traj_df.drop_duplicates(subset='StudentId')['CourseType']
        .value_counts(dropna=False)
    )
    print("\nStudents by course type:")
    print(n_students_per_course.to_string())

    n_students_per_classroom = (
        traj_df.drop_duplicates(subset='StudentId')['Classroom']
        .value_counts(dropna=False)
    )
    print("\nStudents by classroom group:")
    print(n_students_per_classroom.to_string())
    n_known = traj_df.drop_duplicates(subset='StudentId')['Classroom'].notna().sum()
    n_total = traj_df['StudentId'].nunique()
    print(f"({n_known}/{n_total} students have a known classroom group; the rest are NaN)")

    return traj_df


def RunExport():
    survey_df = pd.read_excel(survey_file_path)
    grade_df = pd.read_csv(performance_file_path)

    student_ids = survey_df['StudentId'].unique()
    traj_df, delta_days_dist = BuildRawTrajectoryRows(survey_df, student_ids)
    traj_df = AttachCourseTypeAndGrade(traj_df, grade_df)

    traj_df = traj_df.sort_values(['StudentId', 'delta_days']).reset_index(drop=True)
    traj_df.to_csv(out_csv_path, index=False)
    print(f"\nWrote {traj_df.shape[0]} rows for {traj_df['StudentId'].nunique()} students to {out_csv_path}")

    obs_per_student = traj_df.groupby('StudentId').size()
    print(f"Observations per student: min={obs_per_student.min()}, "
          f"median={obs_per_student.median():.1f}, max={obs_per_student.max()}")
    if delta_days_dist:
        print(f"Delta-day range observed: {min(delta_days_dist)} to {max(delta_days_dist)}")


if __name__ == '__main__':
    RunExport()
