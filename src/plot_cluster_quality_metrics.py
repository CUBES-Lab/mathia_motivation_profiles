import glob
import os
import re

import pandas as pd
import matplotlib.pyplot as plt

# Auto-discovers the growth-model quality-metrics CSVs in data/processed/, named
#   growth_mixture_<variant>_quality_metrics_<construct>.csv
# e.g. growth_mixture_hierarchical_sumscore_quality_metrics_SelfEff.csv
# (written by fit_sumscore_growth_params_hierarchical_clusters.R), and plots each
# metric against the number of clusters. Figures are written to results/.
csv_sources = []

variant_pattern = re.compile(r"^growth_mixture_(.+)_quality_metrics_(.+)\.csv$")
for path in sorted(glob.glob("data/processed/growth_mixture_*_quality_metrics_*.csv")):
    m = variant_pattern.match(os.path.basename(path))
    if not m:
        continue
    variant, construct = m.group(1), m.group(2)
    label = f"{variant}_{construct}"
    csv_sources.append((label, path))

if not csv_sources:
    raise FileNotFoundError(
        "No growth_mixture_<variant>_quality_metrics_<construct>.csv found in data/processed/. "
        "Run fit_sumscore_growth_params_hierarchical_clusters.R first."
    )

for label, csv_file in csv_sources:
    df = pd.read_csv(csv_file)

    # First column is the x-axis; all remaining columns are plotted against it
    x_col = df.columns[0]
    y_cols = df.columns[1:]

    for y in y_cols:
        ax = df.plot(x=x_col, y=y, kind="line", marker="o",
                     title=f"{label}: {y} vs {x_col}")
        ax.set_xlabel(x_col)
        ax.set_ylabel(y)
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        out_path = f"results/{label}_{y.lower()}_vs_{x_col.lower()}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Wrote {out_path}")
