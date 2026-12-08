import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from datetime import datetime

student_id_map_file = 'data/processed/student_id_session_map.csv'
cog_tutor_data_file_path = 'data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv'
steps_data_file_path = 'data/raw/ds613_student_step_All_Data_1884_2015_0817_114203.csv'
session_threshold_hours = 5
do_include_so_far_features = True
do_include_correct_step_per_kc_features = True

def GetStudentsPerClassDict():
    students_per_class_dict = {}
    student_id_map_df = pd.read_csv(student_id_map_file)
    student_id_map_df_renamed = student_id_map_df.rename(columns={
        'Anon Student Id': 'Student ID',
        'Session Id': 'ID'})

    cog_tutor_df = pd.read_csv(cog_tutor_data_file_path)
    cog_tutor_df = cog_tutor_df.merge(
        student_id_map_df_renamed,
        on='ID',
        how='left')

    unique_classes = cog_tutor_df['ClassTitle'].unique()
    for unique_class in unique_classes:
        if unique_class != '':
            students_per_class_dict[unique_class] = cog_tutor_df.loc[cog_tutor_df['ClassTitle'] == unique_class, 'Student ID'].tolist()

    return students_per_class_dict

def GetSessionStartTimesForClass(all_sessions_df, class_name):
    students_per_class_dict = GetStudentsPerClassDict()
    students_in_class = students_per_class_dict[class_name]

    class_session_df = all_sessions_df.loc[all_sessions_df['Anon Student Id'].isin(students_in_class),:].copy()
    class_session_df['Step Start Datetime'] = pd.to_datetime(class_session_df['Step Start Time'])
    class_session_df['Step Start Day'] = class_session_df['Step Start Datetime'].dt.strftime('%Y/%m/%d')
    #class_session_start_times = class_session_df.groupby('Step Start Day')['Step Start Datetime'].min().tolist()

    class_session_start_times = []
    unique_class_days = class_session_df['Step Start Day'].dropna().unique().tolist()
    for unique_class_day in unique_class_days:
        unique_class_day_start_times = class_session_df.loc[class_session_df['Step Start Day'] == unique_class_day, :].groupby('Anon Student Id')['Step Start Datetime'].min().tolist()
        class_session_start_times.append(min(unique_class_day_start_times))

    #start_datetimes_per_student = sorted(class_session_df.groupby('Anon Student Id')['Step Start Datetime'].min().tolist())
    #start_datetimes_per_student = sorted([datetime.strptime(x, "%m/%d/%Y %H:%M") for x in class_session_df['Step Start Time'].tolist() if isinstance(x, str)])

    #class_session_start_times = []
    #per_session_start_time_list = []
    #last_start_time = None
    #for i in range(len(start_datetimes_per_student)):
    #    if last_start_time is None:
    #        last_start_time = start_datetimes_per_student[i]
    #        per_session_start_time_list.append(last_start_time)
    #    else:
    #        if (start_datetimes_per_student[i] - last_start_time).total_seconds()/3600 < session_threshold_hours:
    #            per_session_start_time_list.append(start_datetimes_per_student[i])
    #            last_start_time = start_datetimes_per_student[i]
    #        else:
    #            per_session_start_timestamps = [dt.timestamp() for dt in per_session_start_time_list]
    #            mean_session_start_timestamp = sum(per_session_start_timestamps) / len(per_session_start_timestamps)
    #            mean_session_start_datetime = datetime.fromtimestamp(mean_session_start_timestamp)
    #            class_session_start_times.append(mean_session_start_datetime)
    #            per_session_start_time_list = []
    #            last_start_time = None

    #if len(per_session_start_time_list) > 0:
    #    per_session_start_timestamps = [dt.timestamp() for dt in per_session_start_time_list]
    #    mean_session_start_timestamp = sum(per_session_start_timestamps) / len(per_session_start_timestamps)
    #    mean_session_start_datetime = datetime.fromtimestamp(mean_session_start_timestamp)
    #    class_session_start_times.append(mean_session_start_datetime)

    return class_session_start_times

def ExtractSessionFeatures(session_df, all_sessions_df, unique_kcs, student_to_class_dict, class_start_times_cache):
    student_id = session_df['Anon Student Id'].unique()[0] # Should be only one

    # PERFORMANCE FIX (2026-09-16): this used to call GetStudentsPerClassDict()
    # (re-reads + re-merges 2 CSVs from disk) and GetSessionStartTimesForClass()
    # (filters/parses timestamps for every row in the student's ENTIRE class,
    # then groups by day and by student) FROM SCRATCH on every call -- and this
    # function is called once per SESSION, not once per student. Neither
    # computation depends on which session or student is currently being
    # processed, only on which class -- so the original code was redoing the
    # same expensive whole-class computation once per session across the whole
    # dataset, which made runtime scale with total session count rather than
    # student count or class count. `student_to_class_dict` and
    # `class_start_times_cache` are built/memoized once in
    # DoGenerateSessionLevelFeatures() and passed in here, so each class's
    # session-start-time computation now happens at most once, no matter how
    # many students or sessions share that class. Behavior is unchanged --
    # same lookup, same GetSessionStartTimesForClass() result -- only the
    # redundant recomputation is removed.
    class_name = student_to_class_dict.get(student_id)
    if class_name is not None:
        if class_name not in class_start_times_cache:
            class_start_times_cache[class_name] = GetSessionStartTimesForClass(all_sessions_df, class_name)
        session_start_time_means_for_class = class_start_times_cache[class_name]
    else:
        print("Error: Could not find the class for student: "+student_id)

    # Step duration
    #step_start_times = [datetime.strptime(x, "%m/%d/%Y %H:%M") for x in session_df['Step Start Time']]
    #step_end_times = [datetime.strptime(x, "%m/%d/%Y %H:%M") for x in session_df['Step End Time']]
    #step_duration_sec = []
    #for i in range(len(step_start_times)):
    #    step_duration_sec.append((step_end_times[i] - step_start_times[i]).total_seconds())
    #session_df['Step Duration'] = step_duration_sec
    #step_duration_per_problem_mean = session_df.groupby("Problem Hierarchy")['Step Duration'].mean()
    #step_duration_per_problem_std = session_df.groupby("Problem Hierarchy")['Step Duration'].std()
    if len(session_df['Step Start Time'].dropna()) == 0 or len(session_df['Step End Time'].dropna()) == 0:
        return None

    session_start_datetime = min([datetime.strptime(x, "%m/%d/%Y %H:%M") for x in session_df['Step Start Time'].dropna().tolist()])
    session_end_datetime = max([datetime.strptime(x, "%m/%d/%Y %H:%M") for x in session_df['Step End Time'].dropna().tolist()])
    step_duration_mean = session_df['Step Duration (sec)'].astype(float).mean()
    step_duration_std = session_df['Step Duration (sec)'].astype(float).std()
    correct_step_duration_mean = session_df['Correct Step Duration (sec)'].astype(float).mean()
    correct_step_duration_std = session_df['Correct Step Duration (sec)'].astype(float).std()
    error_step_duration_mean = session_df['Error Step Duration (sec)'].astype(float).mean()
    error_step_duration_std = session_df['Error Step Duration (sec)'].astype(float).std()
    first_attempt_correct_percentage = (session_df['First Attempt'] == 'correct').astype(int).mean()
    incorrect_step_mean = session_df['Incorrects'].astype(int).mean()
    incorrect_step_std = session_df['Incorrects'].astype(int).std()
    hints_step_mean = session_df['Hints'].astype(int).mean()
    hints_step_std = session_df['Hints'].astype(int).std()
    correct_step_mean = session_df['Corrects'].astype(int).mean()
    correct_step_std = session_df['Corrects'].astype(int).std()
    error_to_correct_step_duration_mean = session_df.loc[session_df['First Attempt'] == 'incorrect', 'Step Duration (sec)'].mean()
    error_to_correct_step_duration_std = session_df.loc[session_df['First Attempt'] == 'incorrect', 'Step Duration (sec)'].std()
    step_count = session_df.shape[1]
    problem_count = len(session_df['Problem Hierarchy'].unique())

    # Compute the session start delay time using the session start means
    if class_name is not None:
        closest_session_mean_time = min(session_start_time_means_for_class, key=lambda dt: abs(dt - session_start_datetime))
        delay_session_start_time = max((session_start_datetime - closest_session_mean_time).total_seconds(), 0) # Min clamp to zero
        if delay_session_start_time > 30*60:
            delay_session_start_time = np.nan
    else:
        delay_session_start_time = np.nan

    if do_include_correct_step_per_kc_features:
        correct_step_duration_mean_per_kc_cols = [f'Correct Step Duration for {kc} (sec) Session Mean' for kc in unique_kcs]
        correct_step_duration_mean_per_kc_vals = len(unique_kcs)*[np.nan]
        #correct_step_duration_vals = session_df['Correct Step Duration (sec)'].astype(float).tolist()
        #kcs_vals = session_df['KC (Unique-step)'].tolist()
        session_df_copy = session_df.copy()
        session_df_copy.loc[:, 'Correct Step Duration (sec)'] = session_df_copy['Correct Step Duration (sec)'].astype(float).values
        correct_step_duration_per_kc_means = session_df_copy.groupby('KC (Unique-step)')['Correct Step Duration (sec)'].mean()
        for kc in correct_step_duration_per_kc_means.index:
            kc_val = correct_step_duration_per_kc_means.loc[kc]
            kc_col_idx = unique_kcs.index(kc)
            correct_step_duration_mean_per_kc_vals[kc_col_idx] = kc_val
    else:
        correct_step_duration_mean_per_kc_cols = []
        correct_step_duration_mean_per_kc_vals = []

    session_feats_df = pd.Series([datetime.strftime(session_start_datetime, "%m/%d/%Y %H:%M"), datetime.strftime(session_end_datetime, "%m/%d/%Y %H:%M"), class_name, delay_session_start_time, step_duration_mean, step_duration_std, correct_step_duration_mean, correct_step_duration_std, error_step_duration_mean, error_step_duration_std, first_attempt_correct_percentage, incorrect_step_mean, incorrect_step_std, hints_step_mean, hints_step_std, correct_step_mean, correct_step_std, error_to_correct_step_duration_mean, error_to_correct_step_duration_std, problem_count, step_count]+correct_step_duration_mean_per_kc_vals, index=['Session Start Time', 'Session End Time', 'Class Title', 'Delay Session Start Time (sec)', 'Step Duration (sec) Session Mean', 'Step Duration (sec) Session Std', 'Correct Step Duration (sec) Session Mean', 'Correct Step Duration (sec) Session Std', 'Error Step Duration (sec) Session Mean', 'Error Step Duration (sec) Session Std', 'First Attempt Correct Session Percentage Mean', 'Incorrect Step Session Mean', 'Incorrect Step Session Std', 'Hints Step Session Mean', 'Hints Step Session Std', 'Correct Step Session Mean', 'Correct Step Session Std', 'Error To Correct Step Duration Mean', 'Error To Correct Step Duration Std', 'Problem Count Session', 'Step Count Session']+correct_step_duration_mean_per_kc_cols)

    return session_feats_df

def DoGenerateSessionLevelFeatures():
    df = pd.read_csv(steps_data_file_path)

    # First fill bad values with nan
    df = df.replace('.', np.nan)

    unique_kcs = sorted(df['KC (Unique-step)'].dropna().unique().tolist(), key=lambda x: int(x[2:]))
    if do_include_so_far_features:
        max_kc_id = int(unique_kcs[-1][2:])
        unique_units = sorted(df['Problem Hierarchy'].dropna().unique().tolist())
        unique_units_idx_dict = {element: index for index, element in enumerate(unique_units)}
        unique_unit_categories = np.unique([x.split(',')[0] for x in unique_units])
        unique_unit_categories_idx_dict = {element: index for index, element in enumerate(unique_unit_categories)}

    # PERFORMANCE FIX (2026-09-16): build these ONCE, outside the per-student/
    # per-session loop -- see the note in ExtractSessionFeatures() for why.
    # `class_start_times_cache` is deliberately mutated in place by
    # ExtractSessionFeatures() so each class's session-start-times are
    # computed at most once across this whole run, not once per session.
    students_per_class_dict = GetStudentsPerClassDict()
    student_to_class_dict = {}
    for class_name_, students_in_class_ in students_per_class_dict.items():
        for student_in_class_ in students_in_class_:
            # first match wins, matching the original loop's `break` on first
            # hit -- a student appearing under >1 class (e.g. a re-assignment
            # or a duplicate row) keeps whichever class was discovered first,
            # not whichever happens to be assigned last here.
            if student_in_class_ not in student_to_class_dict:
                student_to_class_dict[student_in_class_] = class_name_
    class_start_times_cache = {}

    unique_student_ids = df['Anon Student Id'].unique().tolist()
    session_feature_dfs = []
    for uid in tqdm(unique_student_ids):
        student_df = df.loc[df['Anon Student Id'] == uid, :].reset_index()
        step_start_times = student_df['Step Start Time'].dropna()
        start_times = [datetime.strptime(x, "%m/%d/%Y %H:%M") for x in step_start_times.tolist()]
        session_start_indices = []
        for i in range(len(start_times)):
            if i == 0:
                session_start_indices.append(0)
            else:
                if (start_times[i] - start_times[i-1]).total_seconds()/3600 > session_threshold_hours:
                    session_start_indices.append(i)

        if do_include_so_far_features:
            kc_so_far = (max_kc_id+1)*[0]
            student_session_kc_dfs = []
            unit_so_far = len(unique_units)*[0]
            student_session_unit_dfs = []

        if len(session_start_indices) > 1:
            student_session_feature_dfs = []
            for session_idx in range(len(session_start_indices)-1):
                session_start_idx = session_start_indices[session_idx]
                session_end_idx = session_start_indices[session_idx+1]-1
                student_session_df = student_df.iloc[session_start_idx:session_end_idx+1, :]
                student_session_features_df = ExtractSessionFeatures(student_df.iloc[session_start_idx:session_end_idx+1, :], df, unique_kcs, student_to_class_dict, class_start_times_cache)

                if student_session_features_df is not None:
                    student_session_feature_dfs.append(student_session_features_df)
                    if do_include_so_far_features:
                        kc_session_list = student_session_df['KC (Unique-step)'].dropna().unique()
                        for session_kc in kc_session_list:
                            kc_id = int(session_kc[2:])
                            kc_so_far[kc_id] += 1 # Add one to the total kc seen so far
                        student_session_kc_df = pd.DataFrame(data=np.array(kc_so_far+[np.sum(kc_so_far)]).reshape(1, -1), columns=[f'KC{x} So Far' for x in range(max_kc_id+1)]+['Num Unique KCs So Far'])
                        student_session_kc_df = student_session_kc_df[[f'{x} So Far' for x in unique_kcs]+['Num Unique KCs So Far']]
                        student_session_kc_dfs.append(student_session_kc_df)

                        unit_session_list = student_session_df['Problem Hierarchy'].dropna().unique()
                        for session_unit in unit_session_list:
                            unit_idx = unique_units_idx_dict[session_unit]
                            unit_so_far[unit_idx] += 1 # Add one to total units seen so far

                        unit_categories_this_session = [x.split(',')[0] for x in unit_session_list]
                        unit_session_categories = len(unique_unit_categories)*[0]
                        for session_category in unit_categories_this_session:
                            unit_category_idx = unique_unit_categories_idx_dict[session_category]
                            unit_session_categories[unit_category_idx] = 1

                        student_session_unit_df = pd.DataFrame(data=np.array(unit_session_categories+unit_so_far+[np.sum(unit_so_far)]).reshape(1, -1), columns=[f'Problem Category {x}' for x in unique_unit_categories]+[f'Problem Hierarchy {x} So Far' for x in unique_units]+['Num Unique Units So Far'])
                        student_session_unit_dfs.append(student_session_unit_df)

            if len(student_session_feature_dfs) > 0:
                student_features_df = pd.concat(student_session_feature_dfs, axis=1).T
                student_features_df['Student Id'] = uid
                if do_include_so_far_features:
                    student_kcs_df = pd.concat(student_session_kc_dfs, axis=0)
                    student_units_df = pd.concat(student_session_unit_dfs, axis=0)
                    student_features_df = pd.concat([student_features_df.reset_index(drop=True), student_kcs_df.reset_index(drop=True), student_units_df.reset_index(drop=True)], axis=1)
                session_feature_dfs.append(student_features_df)


    session_feature_df = pd.concat(session_feature_dfs, axis=0)
    session_feature_df.to_csv('data/processed/session_level_step_data.csv', index=False, header=True)

    return session_feature_df

if __name__=='__main__':
    DoGenerateSessionLevelFeatures()
