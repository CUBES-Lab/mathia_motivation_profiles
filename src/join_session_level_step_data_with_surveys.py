import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

# IF true, the other labels in the survey data file that measure occurrences "so far" will be included in the output
# BB - the generate_session_level_features.py script does this already, so keep this set to False
do_add_sofar_labels = False

def DoJoinSessionLevelDataWithSurveys():
    # Read data
    session_data_df = pd.read_csv('data/processed/session_level_step_data.csv')
    survey_data_df = pd.read_excel('data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx')
    #survey_data_df = pd.read_csv(os.path.join(os.pardir, 'Data Analysis - Rhidita', 'LongitudinalSummedAGQRDatabyUnit(LongitudinalSummedDatabyUnit)_copy_3_sent_via_teams.csv'))
    student_id_map_df = pd.read_csv('data/processed/student_id_session_map.csv')

    # Rename columns
    student_id_map_df = student_id_map_df.rename(columns={'Session Id': 'Student Id'})
    session_data_df = session_data_df.rename(columns={'Student Id': 'Anon Student Id'})

    # Merge student ID mapping
    session_data_df = session_data_df.merge(student_id_map_df, on='Anon Student Id', how='left')

    # Convert dates once (vectorized operations)
    session_data_df['Session Start Date'] = pd.to_datetime(session_data_df['Session Start Time']).dt.normalize()
    session_data_df['Session End Date'] = pd.to_datetime(session_data_df['Session End Time']).dt.normalize()
    survey_data_df['StartDate'] = pd.to_datetime(survey_data_df['StartTime']).dt.normalize()
    survey_data_df['EndDate'] = pd.to_datetime(survey_data_df['EndTime']).dt.normalize()

    # Define labels
    labels = ['SumAff', 'SumSelfeff', 'SumAgo-map', 'SumAgo-pap', 'SumAgo-pav']

    # Define change in labels since the previous value (to be added to the output)
    change_labels = ['SumAff_ChangeSinceLastSurvey', 'SumSelfeff_ChangeSinceLastSurvey', 'SumAgo-map_ChangeSinceLastSurvey', 'SumAgo-pap_ChangeSinceLastSurvey', 'SumAgo-pav_ChangeSinceLastSurvey']

    #sofar_labels = survey_data_df.columns.tolist()[survey_data_df.columns.tolist().index('KC6271TotalSoFar'):]

    survey_data_df[labels] = survey_data_df[labels].replace('.', np.nan)

    # Pre-allocate columns with NaN to avoid repeated column creation
    for label in labels:
        if label not in session_data_df.columns:
            session_data_df[label] = np.nan

    if do_add_sofar_labels:
        for label in sofar_labels:
            if label not in session_data_df.columns:
                session_data_df[label] = np.nan

    # Filter survey data to only include students that exist in session data
    valid_student_ids = session_data_df['Student Id'].dropna().unique()
    survey_data_df = survey_data_df[survey_data_df['StudentId'].isin(valid_student_ids)]

    # Group survey data by student for faster lookups
    survey_grouped = survey_data_df.groupby('StudentId')

    # Process each student
    for student_id in tqdm(valid_student_ids, desc="Processing students"):
        if pd.isna(student_id):
            continue

        # Get student's session data indices
        student_session_mask = session_data_df['Student Id'] == student_id
        student_session_indices = session_data_df.index[student_session_mask]

        # Get student's survey data once
        try:
            student_survey_data = survey_grouped.get_group(student_id)
        except KeyError:
            continue  # No survey data for this student

        # Pre-filter survey data columns to reduce memory overhead
        survey_labels_data = student_survey_data[['EndDate'] + labels].copy()
        if do_add_sofar_labels:
            survey_sofar_data = student_survey_data[['EndDate'] + sofar_labels].copy()

        # Process each session for this student
        last_survey_values = np.nan*np.zeros(len(labels))
        for session_idx in student_session_indices:
            session_start = session_data_df.loc[session_idx, 'Session Start Date']
            session_end = session_data_df.loc[session_idx, 'Session End Date']

            # Filter survey data for this session's date range
            date_mask = (survey_labels_data['EndDate'] >= session_start) & \
                       (survey_labels_data['EndDate'] <= session_end)

            session_surveys = survey_labels_data.loc[date_mask, labels]

            if not session_surveys.empty:
                # Calculate means for labels
                means = session_surveys.mean(axis=0).to_numpy()
                session_data_df.loc[session_idx, labels] = means

                # Calcuate changes in the means since the last survey
                survey_change_since_last = means - last_survey_values
                session_data_df.loc[session_idx, change_labels] = survey_change_since_last
                valid_mask = ~np.isnan(means)
                last_survey_values[valid_mask] = means[valid_mask]

                # Handle sofar labels
                if do_add_sofar_labels:
                    session_surveys_sofar = survey_sofar_data.loc[date_mask, sofar_labels]
                    if not session_surveys_sofar.empty:
                        maxes = session_surveys_sofar.max(axis=0)
                        session_data_df.loc[session_idx, sofar_labels] = maxes

    # Save result
    session_data_df.to_csv('data/processed/session_level_step_data_with_surveys.csv', index=False, header=True)
    return session_data_df

if __name__ == '__main__':
    DoJoinSessionLevelDataWithSurveys()
