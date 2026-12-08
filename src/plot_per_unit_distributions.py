import re
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import tikzplotlib
from datetime import datetime
from scipy.stats import ttest_1samp, pearsonr
from mpl_toolkits.axes_grid1 import make_axes_locatable

survey_file_path = 'data/restricted/LongitudinalSummedAGQRDatabyUnit.xlsx'
meta_data_file_path = 'data/raw/cog_tutor_data/CognitiveTutorData2011-12_CarvalhoExport.csv'
student_map_file_path = 'data/processed/student_id_session_map.csv'

import matplotlib.pyplot as plt
import numpy as np

do_filter_by_geom_students = False
do_filter_by_alg_students = True


do_transpose_figure = True

# Global font size defaults for the grouped horizontal t-heatmap
PLOT_T_HEATMAP_GROUPED_FONTS = {
    "xtick": 6,
    "ytick": 6,
    "axis_label": 6,
    "star": 11,
    "cbar_label": 6,
    "cbar_tick": 7,
    "annot": 8,
}


def plot_t_heatmap_horizontal_with_grouping(unit_test_t_df, unit_test_p_df, extra_title_str='', tikz_outpath=None):
    """
    Plot a heatmap of t-statistics per unit with significance indicators based on p-values.
    Horizontal orientation: units are on the x-axis (left->right), survey deltas on the y-axis.

    This function:
      - Does not modify the input DataFrames.
      - Removes the Delta Affect row from the plot.
      - Optionally collapses adjacent units whose 4-D t-stat vectors are similar
        (high cosine similarity), preserving temporal order.
      - Shortens unit labels, e.g., 'CTA1-02-surveys-A' -> 'CTA1-02'; groups become
        'CTA1-01-CTA1-03'.
      - Omits title and y-axis label; timeline annotation is placed above the plot.
    """

    # --- local copies so we never mutate caller's DataFrames ---
    t_df = unit_test_t_df.copy()
    p_df = unit_test_p_df.copy()

    # --- helper to shorten unit labels consistently ---
    def _shorten_unit_label(label):
        """
        Examples:
            'CTA1-02-surveys-A'   -> 'CTA1-02'
            'CTA1_12-surveys-b'   -> 'CTA1_12'
            'LCM-surveys-a'       -> 'LCM'
            'WHOLE-NUMBER-OPERATIONS-1' -> 'WN-OP-1'
        """
        s = str(label)

        # 1) Special handling for CTA-style units: grab 'CTA<digit><sep><digit>' at the start
        m = re.match(r'(CTA\d+[._-]\d+)', s, flags=re.IGNORECASE)
        if m:
            return m.group(1)

        # 2) Generic: take the portion before '-surveys' / '_surveys' / '-survey' / '_survey' if present
        for sep in ['-surveys', '_surveys', '-survey', '_survey']:
            lower_s = s.lower()
            idx = lower_s.find(sep)
            if idx != -1:
                s = s[:idx]
                break

        # 3) Trim trailing separators
        s = s.rstrip('_- ')

        # 4) Apply string abbreviations for long words (case-insensitive)
        abbr_map = {
            'WHOLE-NUMBER': 'WN',
            'MIXED-IMPROPER': 'MIX-IMP',
            'FRACTIONS': 'FRAC',
            'FRACTION': 'FRAC',
            'CONVERSTIONS': 'CONV',
            'GRAPHING': 'GRAPH',
            'DECIMALS': 'DEC',
            'DECIMAL': 'DEC',
            'DIVIDING': 'DIV',
            'OPERATIONS': 'OP',
            'OPERATION': 'OP',
            'MULTI-STEP': 'MS',
            'ONE-STEP': '1S',
            'TWO-STEP': '2S',
            'EQUATIONS': 'EQ',
            'EQUATION': 'EQ',
            'EQUIVALENT': 'EQUIV',
            'INEQUALITIES': 'INEQ',
            'INEQUALITY': 'INEQ',
            'NOTATION': 'NOT',
            'FUNCTIONS': 'FUNC',
            'FUNCTION': 'FUNC',
            'PROPERTIES': 'PROP',
            'PROPORTIONS': 'PROP',
            'PROPORTION': 'PROP',
            'LINEAR': 'LIN',
            'INTRODUCTORY': 'INTRO',
            'INTRODUCTION': 'INTRO',
        }

        for long_word, short_word in abbr_map.items():
            pattern = re.compile(long_word, flags=re.IGNORECASE)
            s = pattern.sub(short_word, s)

        # 5) Fallback: if we ended up with empty string, revert to original label
        if s == '':
            s = str(label)

        return s

    # --- 1) Columns used in the main heatmap ---
    # Exclude DeltaDays_Average and the Delta Affect measure.
    cols = []
    for c in t_df.columns:
        if c == 'DeltaDays_Average':
            continue
        if c not in p_df.columns:
            continue
        c_str = str(c)
        # Filter out the Delta Affect dimension; cover both raw and LaTeX-like names.
        if 'Affect' in c_str or c_str.strip() == '$\\Delta$ Affect':
            continue
        cols.append(c)

    rows = t_df.index.to_list()  # units; assumed already sorted by average DeltaDays upstream

    # --- 2) Convert to numeric arrays: T is [unit x survey], P is same shape ---
    T = t_df[cols].astype(float).to_numpy()  # shape: (n_units, n_measures)
    P = p_df[cols].astype(float).to_numpy()

    # ---------- 2.5) GROUP ADJACENT UNITS BY SIMILARITY ----------
    # We will compute cosine similarity between 4-D t-vectors of adjacent units.
    # If similarity >= SIM_THRESHOLD, we merge them into the same group.
    # Group t-vector = mean of member t-vectors.
    # Group p-values = min of member p-values.

    SIM_THRESHOLD = 0.90  # tune this: higher => fewer merges; lower => more merges

    def cosine_similarity(a, b):
        """Cosine similarity for 1D arrays with possible NaNs (ignores NaN dims)."""
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        if not mask.any():
            return -1.0  # treat as dissimilar
        a_m = a[mask]
        b_m = b[mask]
        num = np.dot(a_m, b_m)
        den = np.linalg.norm(a_m) * np.linalg.norm(b_m)
        if den == 0:
            return -1.0
        return num / den

    grouped_T = []
    grouped_P = []
    grouped_labels = []

    if T.shape[0] == 0:
        # Degenerate case: nothing to plot
        return

    current_indices = [0]  # indices in original rows
    current_T = T[0, :].copy()
    current_P = P[0, :].copy()

    for idx in range(1, T.shape[0]):
        next_T = T[idx, :]
        sim = cosine_similarity(current_T, next_T)

        if sim >= SIM_THRESHOLD:
            # Merge this unit into the current group
            current_indices.append(idx)
            # Update group mean for T (ignore NaNs when averaging)
            stacked_T = np.vstack([T[i, :] for i in current_indices])
            current_T = np.nanmean(stacked_T, axis=0)

            # For p-values, take the minimum across the group (conservative for significance)
            stacked_P = np.vstack([P[i, :] for i in current_indices])
            current_P = np.nanmin(stacked_P, axis=0)
        else:
            # Finish current group
            first_label = _shorten_unit_label(rows[current_indices[0]])
            last_label = _shorten_unit_label(rows[current_indices[-1]])
            if len(current_indices) == 1:
                group_label = first_label
            else:
                group_label = f'{first_label}-{last_label}'

            grouped_labels.append(group_label)
            grouped_T.append(current_T.copy())
            grouped_P.append(current_P.copy())

            # Start new group
            current_indices = [idx]
            current_T = T[idx, :].copy()
            current_P = P[idx, :].copy()

    # Flush the last group
    first_label = _shorten_unit_label(rows[current_indices[0]])
    last_label = _shorten_unit_label(rows[current_indices[-1]])
    if len(current_indices) == 1:
        group_label = first_label
    else:
        group_label = f'{first_label}-{last_label}'
    grouped_labels.append(group_label)
    grouped_T.append(current_T.copy())
    grouped_P.append(current_P.copy())

    grouped_T = np.vstack(grouped_T)  # shape: (n_groups, n_measures)
    grouped_P = np.vstack(grouped_P)

    # --- 3) Transpose for plotting: [survey x group] ---
    if do_transpose_figure:
        T_plot = grouped_T.T
        P_plot = grouped_P.T
    else:
        T_plot = grouped_T
        P_plot = grouped_P

    # --- 4) Symmetric color scale around 0 ---
    if np.isfinite(T_plot).any():
        vmax = np.nanmax(np.abs(T_plot))
        if (not np.isfinite(vmax)) or vmax == 0:
            vmax = 1.0
    else:
        vmax = 1.0
    vmin = -vmax

    n_groups = len(grouped_labels)
    n_measures = len(cols)

    # --- 5) Figure: cap width so it is not excessively wide ---
    if do_transpose_figure:
        fig_width = min(14.0, max(4.5, 0.12 * n_groups + 1.2))
        fig_height = min(3.5, max(2.5, 0.50 * n_measures + 1.5))
    else:
        fig_width= min(3.5, max(2.5, 0.50 * n_measures + 1.5))
        fig_height = min(14.0, max(5.0, 0.18 * n_groups + 1.8))
    #fig, ax = plt.subplots(figsize=(fig_width, fig_height), constrained_layout=True)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    fig.tight_layout()

    # --- 6) Main heatmap ---
    cmap = plt.cm.get_cmap('coolwarm').copy()
    cmap.set_bad(color=(0.9, 0.9, 0.9, 1.0))

    #im = ax.imshow(
    #    T_plot,
    #    cmap=cmap,
    #    vmin=vmin,
    #    vmax=vmax,
    #    aspect='auto',
    #    origin='upper'
    #)
    x_edges = np.arange(T_plot.shape[1] + 1)  # columns (groups)
    y_edges = np.arange(T_plot.shape[0] + 1)  # rows (measures)

    im = ax.pcolormesh(
        x_edges, y_edges, T_plot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        edgecolors="white",
        linewidth=0.1,
        shading="flat",   # <- important
    )
    ax.invert_yaxis()  # pcolormesh y-direction usually flips vs imshow

    # --- 7) Axis ticks & labels (compact font sizes) ---
    if do_transpose_figure:
        ax.set_xticks(np.arange(n_groups) + 0.5)
        ax.set_xticklabels(
            grouped_labels,
            rotation=90,
            ha='center',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["xtick"]
        )
    else:
        ax.set_xticks(np.arange(n_measures))
        ax.set_xticklabels(
            cols,
            rotation=45,
            ha='right',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["xtick"]
        )

    if do_transpose_figure:
        ax.set_yticks(np.arange(n_measures) + 0.5)
        ax.set_yticklabels(
            cols,
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["ytick"]
        )
    else:
        ax.set_yticks(np.arange(n_groups))
        ax.set_yticklabels(
            grouped_labels,
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["ytick"]
        )

    if do_transpose_figure:
        fig.canvas.draw()  # ensure label extents are computed
        renderer = fig.canvas.get_renderer()
        max_label_px = max(
            t.get_window_extent(renderer=renderer).width
            for t in ax.get_yticklabels()
        )
        left_frac = (max_label_px + 6) / fig.bbox.width
        fig.subplots_adjust(left=min(0.30, max(0.18, left_frac)))

    if do_transpose_figure:
        ax.set_xlabel(
            'Unit (ordered by average appearance time in course)',
            labelpad=10,
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["axis_label"]
        )
        ax.set_ylabel('')  # no y-axis label
    else:
        ax.set_xlabel('Survey Delta', labelpad=8, fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["axis_label"])  # no y-axis label
        ax.set_ylabel(
            'Unit (ordered by average appearance time in course)',
            labelpad=8,
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["axis_label"]
        )

    # --- 8) Gridlines ---
    if do_transpose_figure:
        ax.set_xticks(np.arange(0, n_groups, 1), minor=True)
        ax.set_yticks(np.arange(0, n_measures, 1), minor=True)
    else:
        ax.set_xticks(np.arange(-0.5, n_measures, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_groups, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', bottom=False, left=False)

    # --- 9) Significance overlays (in transposed coordinates) ---
    for i in range(T_plot.shape[0]):       # survey index
        for j in range(T_plot.shape[1]):   # group index
            p_val = P_plot[i, j]
            if not np.isfinite(p_val):
                continue

            if p_val < 0.001:
                stars = r'{\normalsize ***}'
            elif p_val < 0.01:
                stars = r'{\normalsize **}'
            elif p_val < 0.05:
                stars = r'{\normalsize *}'
            else:
                stars = ''

            if stars:
                # White background star
                ax.text(
                    j + 0.5, i + 0.5, stars,
                    ha='center', va='center',
                    fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["star"]+2,
                    fontweight='bold',
                    color='white',
                    zorder=9,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground='white')]
                    #bbox=dict(
                    #    boxstyle='round,pad=0.10',
                    #    fc='white', ec='none', alpha=0.7
                    #)
                )
                # Black foreground star
                ax.text(
                    j + 0.5, i + 0.5, stars,
                    ha='center', va='center',
                    fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["star"],
                    fontweight='bold',
                    color='black',
                    zorder=10,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground='white')]
                    #bbox=dict(
                    #    boxstyle='round,pad=0.10',
                    #    fc='white', ec='none', alpha=0.7
                    #)
                )

    # --- 10) Colorbar ---
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.006)
    cbar.set_label(
        't-statistic vs. null dist.',
        fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["cbar_label"]
    )
    cbar.ax.tick_params(labelsize=PLOT_T_HEATMAP_GROUPED_FONTS["cbar_tick"])

    # --- 11) Timeline annotation ABOVE the plot (shorter arrow) ---
    if do_transpose_figure:
        ax.annotate(
            'Earlier units',
            xy=(0.01, 1.07),
            xytext=(0.01, 1.07),
            xycoords='axes fraction',
            ha='left',
            va='center',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["annot"]
        )
        ax.annotate(
            'Later units',
            xy=(0.98, 1.07),
            xytext=(0.98, 1.07),
            xycoords='axes fraction',
            ha='right',
            va='center',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["annot"]
        )
        ax.annotate(
            '',
            xy=(0.90, 1.05),
            xytext=(0.10, 1.05),
            xycoords='axes fraction',
            arrowprops=dict(arrowstyle='-|>', lw=1.0)
        )
    else:
        ax.annotate(
            'Earlier units',
            xy=(-0.02, 0.98),
            xytext=(-0.02, 0.98),
            xycoords='axes fraction',
            ha='right',
            va='top',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["annot"]
        )
        ax.annotate(
            'Later units',
            xy=(-0.02, 0.02),
            xytext=(-0.02, 0.02),
            xycoords='axes fraction',
            ha='right',
            va='bottom',
            fontsize=PLOT_T_HEATMAP_GROUPED_FONTS["annot"]
        )
        ax.annotate(
            '',
            xy=(-0.04, 0.10),
            xytext=(-0.04, 0.90),
            xycoords='axes fraction',
            arrowprops=dict(arrowstyle='-|>', lw=1.0)
        )


    # --- Optional: export as TikZ/PGFPlots for LaTeX figure* (double-column) ---
    if tikz_outpath is not None:
        tikzplotlib.save(
            tikz_outpath,
            axis_width="0.87\\textwidth",
            axis_height="0.2\\textheight",
            extra_axis_parameters=[
                # geometry
                "scale only axis",
                "clip=false",
                "trim axis left",
                "trim axis right",

                # --- FONT CONTROL (LaTeX-side) ---
                "tick label style={font=\\tiny}",
                "xticklabel style={font=\\tiny}",
                "yticklabel style={font=\\tiny, rotate=90, anchor=center}",
                "yticklabels=\\empty",
                "ytick=\\empty",
                "ytick style={draw=none}",

                "label style={font=\\scriptsize}",
                "title style={font=\\scriptsize}",

                # colorbar fonts
                "colorbar style={"
                "  tick label style={font=\\tiny},"
                "  label style={font=\\scriptsize}"
                "}",
            ],
        )

    # --- 12) Layout ---
    plt.show(block=True)
    return fig


def plot_t_heatmap_horizontal(unit_test_t_df, unit_test_p_df, extra_title_str=''):
    """
    Plot a heatmap of t-statistics per unit with significance indicators based on p-values.
    Horizontal orientation: units are on the x-axis (left?right), survey deltas on the y-axis.

    This function:
      - Does not modify the input DataFrames.
      - Removes the ? Affect row from the plot.
      - Shortens unit labels, e.g., 'CTA1-02-surveys-A' ? 'CTA1-02'.
      - Assumes rows (index) are already ordered by time; it annotates that earlier units are on the left.
      - Omits title and y-axis label; timeline annotation is placed above the plot.
    """

    # --- local copies so we never mutate caller's DataFrames ---
    t_df = unit_test_t_df.copy()
    p_df = unit_test_p_df.copy()

    # --- helper to shorten unit labels consistently ---
    def _shorten_unit_label(label):
        """
        Examples:
            'CTA1-02-surveys-A'   -> 'CTA1-02'
            'CTA1_12-surveys-b'   -> 'CTA1_12'
            'LCM-surveys-a'       -> 'LCM'
            'Whatever-surveys-A'  -> 'Whatever'
        """
        s = str(label)

        # 1) Special handling for CTA-style units: grab 'CTA<digit><sep><digit>' at the start
        m = re.match(r'(CTA\d+[._-]\d+)', s, flags=re.IGNORECASE)
        if m:
            return m.group(1)

        # 2) Generic: take the portion before '-surveys' / '_surveys' if present
        for sep in ['-surveys', '_surveys', '-survey', '_survey']:
            idx = s.lower().find(sep)
            if idx != -1:
                s = s[:idx]
                break

        # 3) Trim trailing separators
        s = s.rstrip('_- ')

        # 4) As a fallback, if we ended up with empty string, revert to original label
        if s == '':
            s = str(label)

        return s

    # 1) Columns used in the main heatmap (exclude any DeltaDays_Average column
    #    and drop the ? Affect row/column).
    cols = []
    for c in t_df.columns:
        if c == 'DeltaDays_Average':
            continue
        if c not in p_df.columns:
            continue
        c_str = str(c)
        # Filter out the ? Affect dimension
        if 'Affect' in c_str or c_str.strip() == r'$\Delta$ Affect':
            continue
        cols.append(c)

    rows = t_df.index  # units; assumed already sorted by average DeltaDays upstream

    # 2) Convert to numeric arrays: T is [unit x survey], P is same shape
    T = t_df[cols].astype(float).to_numpy()
    P = p_df[cols].astype(float).to_numpy()

    # 3) Transpose for plotting: [survey x unit]
    T_plot = T.T
    P_plot = P.T

    # 4) Symmetric color scale around 0
    if np.isfinite(T_plot).any():
        vmax = np.nanmax(np.abs(T_plot))
        if (not np.isfinite(vmax)) or vmax == 0:
            vmax = 1.0
    else:
        vmax = 1.0
    vmin = -vmax

    n_units = len(rows)
    n_measures = len(cols)

    # 5) Figure: slightly more compact cells, but with a minimum width/height
    #    so text remains legible. If you paste at ~6-6.5 in width, text will be
    #    a bit smaller than 11-pt body font.
    fig_width = max(6.0, 0.20 * n_units + 2.5)
    fig_height = max(2.5, 0.50 * n_measures + 1.5)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # 6) Main heatmap
    cmap = plt.cm.get_cmap('coolwarm').copy()
    cmap.set_bad(color=(0.9, 0.9, 0.9, 1.0))

    im = ax.imshow(
        T_plot,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect='auto'
    )

    # 7) Axis ticks & labels (with compact font sizes)
    short_unit_labels = [_shorten_unit_label(r) for r in rows]

    # x-axis: units (earlier ? later), y-axis: survey deltas
    ax.set_xticks(np.arange(n_units))
    ax.set_xticklabels(short_unit_labels, rotation=90, ha='center', fontsize=7)

    ax.set_yticks(np.arange(n_measures))
    ax.set_yticklabels(cols, fontsize=7)

    #ax.set_xlabel('Unit (ordered by average appearance time in course)', labelpad=10, fontsize=8)
    #ax.set_ylabel('')

    fig.canvas.draw()  # needed so text extents are known

    # Make left margin big enough for the longest y tick label
    renderer = fig.canvas.get_renderer()
    max_label_px = max(t.get_window_extent(renderer=renderer).width for t in ax.get_yticklabels())
    left_frac = (max_label_px + 10) / fig.bbox.width  # + padding

    fig.subplots_adjust(left=min(0.75, max(0.15, left_frac)))


    # 8) Gridlines
    ax.set_xticks(np.arange(-0.5, n_units, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_measures, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', bottom=False, left=False)

    # 9) Significance overlays (in transposed coordinates), slightly smaller font
    for i in range(T_plot.shape[0]):       # survey index
        for j in range(T_plot.shape[1]):   # unit index
            p_val = P_plot[i, j]
            if not np.isfinite(p_val):
                continue

            if p_val < 0.001:
                stars = '***'
            elif p_val < 0.01:
                stars = '**'
            elif p_val < 0.05:
                stars = '*'
            else:
                stars = ''

            if stars:
                ax.text(
                    j, i, stars,
                    ha='center', va='center',
                    fontsize=7, fontweight='bold', color='black',
                    bbox=dict(
                        boxstyle='round,pad=0.10',
                        fc='white', ec='none', alpha=0.7
                    )
                )

    # 10) Colorbar (legend) without "(0)" in the label, smaller fonts
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.01)
    cbar.set_label('t-statistic vs. null dist.', fontsize=8)
    cbar.ax.tick_params(labelsize=8)

    # 11) Timeline annotation ABOVE the plot (shorter arrow, slightly above labels)
    # Text a bit above axis, arrow slightly lower but not touching tick labels.
    ax.annotate(
        'Earlier units',
        xy=(0.02, 1.07),
        xytext=(0.02, 1.07),
        xycoords='axes fraction',
        ha='left', va='center', fontsize=8
    )
    ax.annotate(
        'Later units',
        xy=(0.98, 1.07),
        xytext=(0.98, 1.07),
        xycoords='axes fraction',
        ha='right', va='center', fontsize=8
    )
    ax.annotate(
        '',
        xy=(0.93, 1.05),
        xytext=(0.07, 1.05),
        xycoords='axes fraction',
        arrowprops=dict(arrowstyle='-|>', lw=1.0)
    )

    # 12) Layout
    plt.tight_layout()
    plt.show(block=False)
    return fig


def plot_t_heatmap(unit_test_t_df, unit_test_p_df, extra_title_str=''):
    """
    Plot a heatmap of t-statistics per unit with significance indicators based on p-values,
    and add a right-hand overlay column showing DeltaDays_Average (heat strip with values).
    """
    extra_title_str_full = extra_title_str
    if extra_title_str != '':
        extra_title_str_full = f'[{extra_title_str}] '

    # 1) Extract matching columns (ignore DeltaDays_Average in main heatmap)
    cols = [c for c in unit_test_t_df.columns
            if c != 'DeltaDays_Average' and c in unit_test_p_df.columns]
    rows = unit_test_t_df.index

    # 2) Convert to numeric numpy arrays
    T = unit_test_t_df[cols].astype(float).to_numpy()
    P = unit_test_p_df[cols].astype(float).to_numpy()

    # 3) Symmetric color scale around 0
    vmax = np.nanmax(np.abs(T)) if np.isfinite(T).any() else 1.0
    vmin = -vmax

    # 4) Create figure and main axes
    fig, ax = plt.subplots(figsize=(1.6 * len(cols) + 4, 0.6 * len(rows) + 5))

    cmap = plt.cm.get_cmap('coolwarm').copy()
    cmap.set_bad(color=(0.9, 0.9, 0.9, 1.0))
    im = ax.imshow(T, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')

    # 5) Axes labels and ticks
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, ha='center')
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel('Change in Survey Value Since Previous Survey (t-statistic)', labelpad=5)
    ax.set_ylabel('Unit', labelpad=15)
    ax.set_title(f'{extra_title_str_full}Per-Unit t-Statistics for Survey Score Changes Sorted By Unit\'s Average Delta Days\n(stars denote significance, *[p < .05], **[p < .01], ***[p < .001])', pad=10)

    # 6) Gridlines
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=0.8)
    ax.tick_params(which='minor', bottom=False, left=False)

    # 7) Significance overlays
    for i in range(T.shape[0]):
        for j in range(T.shape[1]):
            p = P[i, j]
            if not np.isfinite(p):
                continue
            if p < 0.001:
                stars = '***'
            elif p < 0.01:
                stars = '**'
            elif p < 0.05:
                stars = '*'
            else:
                stars = ''
            if stars:
                ax.text(j, i, stars, ha='center', va='center',
                        fontsize=11, fontweight='bold', color='black',
                        bbox=dict(boxstyle='round,pad=0.15',
                                  fc='white', ec='none', alpha=0.7))

    # --- Overlay for DeltaDays_Average between plot and colorbar ---
    divider = make_axes_locatable(ax)
    overlay_ax = None
    if 'DeltaDays_Average' in unit_test_t_df.columns:
        overlay_ax = divider.append_axes("right", size="10%", pad=0.3)
        delta_avg = unit_test_t_df.loc[rows, 'DeltaDays_Average'].astype(float)
        overlay_data = delta_avg.to_numpy().reshape(-1, 1)

        overlay_cmap = plt.cm.get_cmap('viridis').copy()
        overlay_cmap.set_bad(color=(0.9, 0.9, 0.9, 1.0))

        if np.isfinite(overlay_data).any():
            ov_min, ov_max = np.nanmin(overlay_data), np.nanmax(overlay_data)
            if not np.isfinite(ov_min) or not np.isfinite(ov_max) or ov_min == ov_max:
                ov_min, ov_max = 0.0, 1.0
        else:
            ov_min, ov_max = 0.0, 1.0

        ov = overlay_ax.imshow(overlay_data, aspect='auto', cmap=overlay_cmap,
                               vmin=ov_min, vmax=ov_max)

        # Remove all y tick labels on the overlay axis
        overlay_ax.set_yticks([])
        overlay_ax.set_xticks([])
        overlay_ax.yaxis.set_ticklabels([])

        overlay_ax.set_title('Avg Delta Days', pad=6, fontsize=10)

        # Annotate numeric Days values
        for i, val in enumerate(delta_avg):
            if np.isfinite(val):
                norm_val = (val - ov_min) / (ov_max - ov_min + 1e-12)
                txt_color = 'black' if norm_val > 0.65 else 'white'
                overlay_ax.text(0, i, f'{val:.1f}', ha='center', va='center',
                                fontsize=9, color=txt_color)

        for spine in overlay_ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)

        # Colorbar to the right of overlay
        cax = divider.append_axes("right", size="3%", pad=0.25)
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label('t-statistic vs. null distribution')

    else:
        # Fallback: no overlay column
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('t-statistic vs. 0')

    # 9) Adjust layout: tighter and balanced
    plt.subplots_adjust(top=0.9, bottom=0.05, left=0.30, right=0.95)
    fig.align_ylabels([ax] + ([overlay_ax] if overlay_ax is not None else []))

    plt.show(block=False)
    return fig

def PlotPerUnitDistributions(df, student_ids, sit_survey_cols, disp_survey_cols, extra_title_str='', save_prefix=''):
    delta_day_threshold_min = 5
    delta_day_threshold_max = 50

    # Preprocessing
    df.replace('.', np.nan, inplace=True)

    # Delta day calculation
    df['DeltaDays'] = np.nan*np.zeros(df.shape[0])
    for student_id in student_ids:
        student_mask = df['StudentId'] == student_id
        student_df = df[student_mask]
        if student_df.shape[0] == 0:
            continue

        end_times = np.array(student_df['EndTime'])

        sort_indices = np.argsort(end_times)
        end_times = end_times[sort_indices]
        survey_scores_mat = student_df.loc[student_df.index[sort_indices], sit_survey_cols].to_numpy()

        delta_days = [(x-end_times[0]).astype('timedelta64[D]').astype(int) for x in end_times]

        df.loc[student_mask, 'DeltaDays'] = delta_days

    # Filter out rows with delta days outside the valid range
    #valid_delta_days_mask = (df['DeltaDays'] >= delta_day_threshold_min) & (df['DeltaDays'] <= delta_day_threshold_max)
    valid_delta_days_mask = ~df['DeltaDays'].isna()
    df = df.loc[valid_delta_days_mask, :]
    unique_units = df['Unit'].unique().tolist()

    # Plot the distribution of delta days per unit
    units = np.array(df['Unit'].unique().tolist())
    num_subplot_rows = int(math.sqrt(len(units)))
    num_subplot_cols = int(math.ceil(len(units)/num_subplot_rows))
    #fig_delta_units, axs_delta_units = plt.subplots(num_subplot_rows, num_subplot_cols, figsize=(20, 12))
    #fig_delta_units.suptitle('Delta Days Distribution Per Unit')
    #for unit_idx in range(len(units)):
    #    col_idx = int(unit_idx/num_subplot_rows)
    #    row_idx = unit_idx%(num_subplot_cols-1)
    #    axs_delta_units[row_idx, col_idx].hist(df.loc[df['Unit'] == units[unit_idx], 'DeltaDays'], bins=delta_day_threshold_max-delta_day_threshold_min+1, range=(delta_day_threshold_min, delta_day_threshold_max))
    #    axs_delta_units[row_idx, col_idx].set_ylim((0, 25))
    #    axs_delta_units[row_idx, col_idx].set_title(units[unit_idx])
    #plt.show(block=False)

    # Plot the distribution of changes in sit_survey_cols per unit
    for sit_survey in sit_survey_cols:
        df[f'Delta_{sit_survey}'] = np.nan*np.zeros(df.shape[0])

        # Compute the delta sit_survey per student over time
        sit_survey_df = df[['StudentId', 'Unit', sit_survey]]
        for student_id in student_ids:
            student_mask = sit_survey_df['StudentId'] == student_id
            student_sit_survey_df = sit_survey_df[student_mask]
            if student_sit_survey_df.shape[0] == 0:
                continue

            last_val_idx = np.nan
            student_sit_survey_vals = student_sit_survey_df[sit_survey].tolist()
            for i in range(student_sit_survey_df.shape[0]):
                cur_val = student_sit_survey_vals[i]
                if not np.isnan(cur_val):
                    if not np.isnan(last_val_idx):
                        student_sit_survey_delta = cur_val - student_sit_survey_vals[last_val_idx]
                        for j in range(last_val_idx+1, i+1):
                            df.loc[student_sit_survey_df.index[j], f'Delta_{sit_survey}'] = student_sit_survey_delta
                    last_val_idx = i

        #fig_sit_survey_units, axs_sit_survey_units = plt.subplots(num_subplot_rows, num_subplot_cols, figsize=(20, 12))
        #fig_sit_survey_units.suptitle(f'Relative change in {sit_survey} survey per unit')
        #for unit_idx in range(len(units)):
        #    col_idx = int(unit_idx/num_subplot_rows)
        #    row_idx = unit_idx%(num_subplot_cols-1)
        #    hist_data = df.loc[df['Unit'] == units[unit_idx], f'Delta_{sit_survey}']
        #    if ~hist_data.isna().all():
        #        axs_sit_survey_units[row_idx, col_idx].hist(hist_data, bins=30, range=(-30, 30))
        #        #axs_sit_survey_units[row_idx, col_idx].set_ylim((0, 25))
        #        axs_sit_survey_units[row_idx, col_idx].set_title(units[unit_idx])
        #plt.show(block=False)

    # Calculate which units are statistically different from a null distribution
    delta_sit_survey_cols = [f'Delta_{sit_survey}' for sit_survey in sit_survey_cols]
    null_test_t_df = pd.DataFrame(data=np.nan*np.zeros((len(units), len(sit_survey_cols))), index=units, columns=delta_sit_survey_cols)
    null_test_p_df = pd.DataFrame(data=np.nan*np.zeros((len(units), len(sit_survey_cols))), index=units, columns=delta_sit_survey_cols)
    for unit in units:
        unit_df = df[df['Unit'] == unit]
        for col in delta_sit_survey_cols:
            if np.any(~unit_df[col].isna()):
                null_test_res = ttest_1samp(unit_df[col].dropna(), popmean=0)
                null_test_t_df.loc[unit, col] = null_test_res.statistic
                null_test_p_df.loc[unit, col] = null_test_res.pvalue

    # Sort this null_test_t_df and p_df by the delta days mean. Make a plot of the t value and color based on significant from p_val
    unit_delta_day_avg = np.array(len(units)*[np.nan])
    for unit_idx in range(len(units)):
        unit_delta_day_avg[unit_idx] = df.loc[df['Unit'] == units[unit_idx], 'DeltaDays'].mean(axis=0)

    unit_delta_day_avg_sort_idx = np.argsort(unit_delta_day_avg)
    sorted_unit_delta_day_avg = unit_delta_day_avg[unit_delta_day_avg_sort_idx]
    sorted_units_by_delta_day = units[unit_delta_day_avg_sort_idx]
    null_test_t_df = null_test_t_df.loc[sorted_units_by_delta_day, :]
    null_test_t_df['DeltaDays_Average'] = sorted_unit_delta_day_avg
    null_test_p_df = null_test_p_df.loc[sorted_units_by_delta_day, :]
    null_test_p_df['DeltaDays_Average'] = sorted_unit_delta_day_avg


    remap_col_names = {'Delta_SumAff': r'$\Delta$ Affect', 'Delta_SumSelfeff': r'$\Delta$ Self-Eff', 'Delta_SumAgo-map': r'$\Delta$ MAP', 'Delta_SumAgo-pap': r'$\Delta$ PAP', 'Delta_SumAgo-pav': '$\Delta$ PAV'}
    new_null_test_t_df = null_test_t_df.copy()
    new_null_test_p_df = null_test_p_df.copy()
    new_null_test_t_df.rename(columns=remap_col_names, inplace=True)
    new_null_test_p_df.rename(columns=remap_col_names, inplace=True)
    #plot_t_heatmap(new_null_test_t_df, new_null_test_p_df, extra_title_str=extra_title_str)
    #plot_t_heatmap_horizontal(new_null_test_t_df, new_null_test_p_df, extra_title_str=extra_title_str)
    #plot_t_heatmap_horizontal_with_grouping(new_null_test_t_df, new_null_test_p_df, extra_title_str=extra_title_str)
    plot_t_heatmap_horizontal_with_grouping(
        new_null_test_t_df,
        new_null_test_p_df,
        extra_title_str=extra_title_str,
        tikz_outpath="results/" + save_prefix + "t_heatmap_grouped.tex",
    )


    # Calculate the correlation between the delta time average per unit and the relative change average per unit
    x = null_test_t_df['DeltaDays_Average'].astype(float)
    corr_rows = []
    for sit_survey in sit_survey_cols:
        y = null_test_t_df[f'Delta_{sit_survey}'].astype(float)
        valid = x.notna() & y.notna()
        n = int(valid.sum())

        if n >= 3:
            r, p = pearsonr(x[valid].to_numpy(), y[valid].to_numpy())
        else:
            r, p = (np.nan, np.nan)

        corr_rows.append({
            'DeltaColumn': f'Delta_{sit_survey}',
            'Pearson_r': r,
            'Pearson_p': p,
            'N_units': n
        })

    corr_df = pd.DataFrame(corr_rows).set_index('DeltaColumn')

    # Sort by p-value for easier reading
    corr_df = corr_df.sort_values('Pearson_p', na_position='last')

    # Display the correlation results
    print('\nCorrelation between DeltaDays_Average and per-unit delta-survey')
    print(corr_df.to_string(index=True))

    null_test_t_df.to_csv('data/processed/'+save_prefix+'unit_survey_t_stats.csv', index=True, header=True)
    null_test_p_df.to_csv('data/processed/'+save_prefix+'unit_survey_p_stats.csv', index=True, header=True)

    return

def RunAnalysis():
    df = pd.read_excel(survey_file_path)
    student_id_map_df = pd.read_csv(student_map_file_path)
    meta_data_df = pd.read_csv(meta_data_file_path)

    student_ids = df['StudentId'].unique()
    sit_survey_cols = ['SumAff', 'SumSelfeff', 'SumAgo-map', 'SumAgo-pap', 'SumAgo-pav']
    disp_survey_cols = ['', 'SelfEff', 'MAP', 'PAP', 'PAV']

    # Filter by students in the alg/geom classes
    if do_filter_by_geom_students or do_filter_by_alg_students:
        class_type_df = pd.merge(meta_data_df[['ID', 'ClassTitle']], student_id_map_df, how='inner', left_on='ID', right_on='Session Id')
        if do_filter_by_geom_students:
            class_students_df = class_type_df.loc[class_type_df['ClassTitle'].str.contains('Geom'), :]
        elif do_filter_by_alg_students:
            class_students_df = class_type_df.loc[class_type_df['ClassTitle'].str.contains('Alg'), :]
        student_ids = np.array([x for x in student_ids if x in class_students_df['ID'].tolist()])

    PlotPerUnitDistributions(df, student_ids, sit_survey_cols, disp_survey_cols)

if __name__=="__main__":
    RunAnalysis()
