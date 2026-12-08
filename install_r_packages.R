## Installs the R packages used by the scripts in src/.
## Run from the repository root:  Rscript install_r_packages.R

packages <- c("lme4", "dplyr", "tidyr", "stringr", "ggplot2", "cluster")
missing <- packages[!vapply(packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
} else {
  cat("All required R packages are already installed.\n")
}
