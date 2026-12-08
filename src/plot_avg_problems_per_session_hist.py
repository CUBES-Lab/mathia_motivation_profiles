import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import tikzplotlib
from pathlib import Path

CSV_IN = "data/processed/session_level_step_data_with_surveys.csv"

# Paper-ish style (Matplotlib-side; TikZ will still be LaTeX-rendered)
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "TeX Gyre Termes"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

df = pd.read_csv(CSV_IN)

# --- column selection ---
student_candidates = ["Student Id", "StudentId", "ID", "Session Id", "Anon Student Id"]
problem_candidates = ["Problem Count Session", "Problem_Count_Session", "Problem Count", "Problem_Count", "Total_Problems"]

student_col = next((c for c in student_candidates if c in df.columns), None)
problem_col = next((c for c in problem_candidates if c in df.columns), None)
if student_col is None:
    raise KeyError(f"Missing student id column. Found cols: {list(df.columns)[:40]} ...")
if problem_col is None:
    raise KeyError(f"Missing problem count column. Found cols: {list(df.columns)[:40]} ...")

df[problem_col] = pd.to_numeric(df[problem_col], errors="coerce")

# per-student mean problems/session
per_student_avg = (
    df.dropna(subset=[student_col, problem_col])
      .groupby(student_col)[problem_col]
      .mean()
      .to_numpy()
)

# --- histogram (manual bins so TikZ export is stable) ---
bins = 25
counts, edges = np.histogram(per_student_avg, bins=bins)
centers = 0.5 * (edges[:-1] + edges[1:])
widths = np.diff(edges)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.bar(centers, counts, width=0.95 * widths, align="center", edgecolor="black")
ax.set_xlabel("Avg. Problems Completed per Session (per student)")
ax.set_ylabel("Number of Students")
ax.set_title("Average Problems Completed per Session")
fig.tight_layout()

tikz_path = "results/hist_avg_problems_per_session.tex"
tikzplotlib.save(
    str(tikz_path),
    figure=fig,
    axis_width="0.9\\columnwidth",
    axis_height="0.55\\columnwidth",
    standalone=False,
    extra_axis_parameters=[
        "tick label style={font=\\small}",
        "label style={font=\\small}",
        "title style={font=\\small}",
    ],
)

print(f"[OK] student_col='{student_col}', problem_col='{problem_col}'")
print(f"[OK] Wrote TikZ: {tikz_path}")

plt.show()
