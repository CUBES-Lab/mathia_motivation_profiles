import os
import numpy as np
import pandas as pd

survey_data_file = 'data/restricted/ds613_survey_responses_v2_LEIGHSWORKINGFILE.xlsx'

def GenerateStudentIDMap():
    survey_df = pd.read_excel(survey_data_file)
    anon_student_id = survey_df['Anon Student Id'].tolist()
    session_student_id = survey_df['Session Id'].tolist()
    session_student_id = [x.split(' ')[1] for x in session_student_id]

    out_df = pd.DataFrame(data=[anon_student_id, session_student_id]).transpose()
    out_df.columns = ['Anon Student Id', 'Session Id']
    out_df = out_df.drop_duplicates()
    out_df.to_csv('data/processed/student_id_session_map.csv', index=False, header=True)
    return

if __name__=='__main__':
    GenerateStudentIDMap()
