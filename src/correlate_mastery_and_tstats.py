import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def DoCorrelateMasteryAndTStats():
    tstat_df = pd.read_csv('data/processed/unit_survey_t_stats.csv')
    pstat_df = pd.read_csv('data/processed/unit_survey_p_stats.csv')
    mastery_df = pd.read_csv('data/processed/unit_mastery_summary.csv')

    mastery_cols = mastery_df.columns[1:].tolist()
    delta_survey_cols = tstat_df.columns[1:].tolist()

    tstat_df.columns = ['Unit'] + tstat_df.columns[1:].tolist()
    pstat_df.columns = ['Unit'] + pstat_df.columns[1:].tolist()
    mastery_df['Unit'] = [x.split(',')[0].replace('Unit ', '') for x in mastery_df['Problem Hierarchy']]

    tstat_mastery_df = pd.merge(mastery_df, tstat_df, how='inner', on='Unit')
    pstat_mastery_df = pd.merge(mastery_df, pstat_df, how='inner', on='Unit')

    tstat_mastery_df = tstat_mastery_df.set_index('Unit')
    pstat_mastery_df = pstat_mastery_df.set_index('Unit')
    t_corr = tstat_mastery_df[mastery_cols+delta_survey_cols].corr()
    p_corr = pstat_mastery_df[mastery_cols+delta_survey_cols].corr()

    # --- Extract only cross-correlations between mastery and survey deltas ---
    t_cross = t_corr.loc[mastery_cols, delta_survey_cols]
    p_cross = p_corr.loc[mastery_cols, delta_survey_cols]

    # --- Plot heatmaps ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    sns.heatmap(t_cross, cmap='coolwarm', center=0, annot=True, fmt=".2f", ax=axes[0])
    sns.heatmap(p_cross, cmap='coolwarm', center=0, annot=True, fmt=".2f", ax=axes[1])
    axes[0].set_title('Correlation between Mastery and Survey T-Stats')
    axes[1].set_title('Correlation between Mastery and Survey P-Stats')
    plt.tight_layout()
    plt.show()

    return

if __name__=='__main__':
    DoCorrelateMasteryAndTStats()
