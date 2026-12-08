## fit_sumscore_growth_params_hierarchical_clusters.R
##
## Raw-sum-score sibling to fit_growth_params_hierarchical_clusters.R, revisiting the same two-step
## design -- (1) fit one classroom-adjusted linear growth model per construct, extract each student's
## BLUPs; (2) hierarchical (Ward's-linkage) clustering on the standardized BLUPs, K selected by
## silhouette/gap-statistic/bootstrap-Jaccard-stability/SmallestClassPctN, with a grade check reported
## but never used for K-selection -- now with raw summed survey scores in place of the CFA-derived
## latent scores.
##
## Why redo this one specifically: this was one of the first two-step (fit-then-cluster) approaches
## tried in this project, built on the CFA latent scores. Those latent scores were later found to have
## a large, systematic occasion-alignment bug (found in the project's internal notes -- ~97%
## of students' CFA "Session" columns don't line up with the same occasions as their raw survey rows),
## and raw scores were confirmed (via RQ1's early-profile-vs-grade test, 12/12 tests significant after
## correction) to recover a real relationship the CFA-based pipeline was masking. This script checks
## whether that same raw-vs-CFA reversal shows up here too.
##
## Every design choice below is copied unchanged from fit_growth_params_hierarchical_clusters.R
## (same lmer() spec, same fallback logic, same K-selection battery, same singular-fit detection,
## same bootstrap-stability implementation) -- the ONLY substantive change is the input file and the
## `constructs` column mapping (raw SumX columns instead of CFA latent columns). This keeps the
## comparison to the earlier CFA-based run as apples-to-apples as possible; anything that differs in
## the results should be attributable to score type, not a change in method.
##
## Input: sumscore_survey_trajectories_by_day.csv, produced by
## export_sumscore_survey_trajectories_by_day.py.
##
## Output naming uses "hierarchical_sumscore" as the variant (distinct from the CFA-based
## "hierarchical" variant, so neither run's output overwrites the other's and both remain available
## side by side for direct comparison):
##   growth_mixture_hierarchical_sumscore_quality_metrics_<construct>.csv
##   growth_mixture_hierarchical_sumscore_class_assignments_<construct>_k_<K>.csv
##   student_ids_per_cluster_growth_mixture_hierarchical_sumscore_<construct>_k_<K>.csv
##   growth_mixture_hierarchical_sumscore_blups_<construct>.csv
##   growth_mixture_hierarchical_sumscore_fitted_trajectories_<construct>.csv
##   growth_mixture_hierarchical_sumscore_dendrogram_<construct>.pdf

library(dplyr)
library(tidyr)
library(lme4)      # install.packages("lme4") if not already installed
library(cluster)   # install.packages("cluster") if not already installed
library(ggplot2)
library(stringr)

set.seed(42)

## ---------------------------------------------------------------------
## Config
## ---------------------------------------------------------------------

raw_trajectories_csv <- "data/processed/sumscore_survey_trajectories_by_day.csv"

constructs <- c(
  SelfEff = "SumSelfeff",
  MAP     = "SumAgo.map",   # read.csv() mangles "SumAgo-map" -> "SumAgo.map"; see note below
  PAP     = "SumAgo.pap",
  PAV     = "SumAgo.pav"
)

# Same eligibility criteria as the CFA-based script, so the two runs are directly comparable.
delta_day_threshold_min <- 5
delta_day_threshold_max <- 50
min_obs_per_student     <- 3

k_min <- 2
k_max <- 6

n_boot       <- 100
boot_frac    <- 0.8

out_prefix <- "growth_mixture_hierarchical_sumscore"


## ---------------------------------------------------------------------
## Load + filter raw trajectories
## ---------------------------------------------------------------------

## Note on column names: sumscore_survey_trajectories_by_day.csv has columns literally named
## "SumAgo-map" / "SumAgo-pap" / "SumAgo-pav" (hyphens, matching the source spreadsheet). R's
## read.csv() with default check.names=TRUE mangles a hyphen in a header into a period, so these
## arrive as SumAgo.map / SumAgo.pap / SumAgo.pav -- the `constructs` mapping above already accounts
## for this. If this script is ever pointed at a CSV read with check.names=FALSE, or the export
## script's column names change, this mapping needs to be checked again.

raw_df <- read.csv(raw_trajectories_csv, stringsAsFactors = FALSE) %>%
  mutate(
    StudentId  = as.character(StudentId),
    delta_days = as.numeric(delta_days),
    Classroom = ifelse(is.na(Classroom) | Classroom == "", "Unknown", Classroom)
  ) %>%
  filter(delta_days >= 0, delta_days <= delta_day_threshold_max)

student_obs_summary <- raw_df %>%
  group_by(StudentId) %>%
  summarise(max_day = max(delta_days), n_obs = n(), .groups = "drop")

eligible_students <- student_obs_summary %>%
  filter(max_day >= delta_day_threshold_min, n_obs >= min_obs_per_student) %>%
  pull(StudentId)

cat(sprintf(
  "Eligible students for hierarchical growth-parameter clustering (raw sum scores): %d (of %d total)\n",
  length(eligible_students), n_distinct(raw_df$StudentId)
))

model_df <- raw_df %>% filter(StudentId %in% eligible_students)

id_map <- model_df %>% distinct(StudentId) %>% mutate(subj = row_number())
model_df <- model_df %>% left_join(id_map, by = "StudentId")

classroom_counts <- model_df %>% distinct(StudentId, Classroom) %>% count(Classroom, sort = TRUE)
cat("\nClassroom counts among eligible students (all constructs pooled):\n")
print(classroom_counts)


## ---------------------------------------------------------------------
## Helpers (copied verbatim from fit_growth_params_hierarchical_clusters.R -- see that script's
## header comments for the full rationale behind each one; not repeated here since nothing about
## the logic itself changed)
## ---------------------------------------------------------------------

ExtractSubjectBLUPs <- function(model) {
  re_list <- ranef(model)
  subj_entries <- re_list[names(re_list) == "subj"]

  if (length(subj_entries) == 1) {
    re <- subj_entries[[1]]
    re <- data.frame(subj = as.integer(rownames(re)), re)
  } else if (length(subj_entries) >= 2) {
    dfs <- lapply(subj_entries, function(x) data.frame(subj = as.integer(rownames(x)), x))
    re <- Reduce(function(a, b) merge(a, b, by = "subj", all = TRUE), dfs)
  } else {
    stop("ranef(model) has no 'subj' grouping-factor entry -- unexpected model structure.")
  }

  names(re)[names(re) == "X.Intercept."] <- "RandomIntercept"
  names(re)[names(re) == "(Intercept)"]  <- "RandomIntercept"
  names(re)[names(re) == "delta_days"]   <- "RandomSlope"

  if (!all(c("RandomIntercept", "RandomSlope") %in% names(re))) {
    stop(sprintf(
      "ExtractSubjectBLUPs: expected RandomIntercept/RandomSlope columns, got: %s",
      paste(names(re), collapse = ", ")
    ))
  }

  re[, c("subj", "RandomIntercept", "RandomSlope")]
}

FitClassroomAdjustedGrowthModel <- function(df, construct_col, construct_label) {
  d <- df %>%
    filter(!is.na(.data[[construct_col]])) %>%
    transmute(subj, StudentId, delta_days, Classroom = factor(Classroom), y = as.numeric(.data[[construct_col]])) %>%
    as.data.frame()

  cat(sprintf(
    "\n#### Construct: %s (n_obs=%d, n_students=%d, n_classrooms=%d) ####\n",
    construct_label, nrow(d), n_distinct(d$subj), n_distinct(d$Classroom)
  ))

  ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

  fit_correlated <- tryCatch(
    lmer(y ~ delta_days * Classroom + (delta_days | subj), data = d, REML = TRUE, control = ctrl),
    error = function(e) {
      cat(sprintf("  Correlated random-effects fit failed: %s\n", conditionMessage(e)))
      NULL
    }
  )

  model <- fit_correlated
  used_uncorrelated <- FALSE
  if (is.null(model) || isSingular(model, tol = 1e-4)) {
    if (!is.null(model)) cat("  Correlated random-effects fit was singular -- refitting with uncorrelated intercept/slope.\n")
    model <- tryCatch(
      lmer(y ~ delta_days * Classroom + (delta_days || subj), data = d, REML = TRUE, control = ctrl),
      error = function(e) {
        cat(sprintf("  Uncorrelated random-effects fit also failed: %s\n", conditionMessage(e)))
        NULL
      }
    )
    used_uncorrelated <- TRUE
  }

  if (is.null(model)) {
    cat(sprintf("  Giving up on %s: no random-effects structure converged.\n", construct_label))
    return(NULL)
  }

  re <- ExtractSubjectBLUPs(model)

  classroom_lookup <- d %>% distinct(subj, StudentId, Classroom)
  blup_df <- re %>%
    left_join(classroom_lookup, by = "subj") %>%
    select(subj, StudentId, Classroom, RandomIntercept, RandomSlope)

  if ("FinalMath" %in% names(df)) {
    grade_lookup <- df %>% distinct(StudentId, FinalMath)
    blup_df <- blup_df %>% left_join(grade_lookup, by = "StudentId")
  }

  blup_df$RandomIntercept_z <- as.numeric(scale(blup_df$RandomIntercept))
  blup_df$RandomSlope_z     <- as.numeric(scale(blup_df$RandomSlope))

  zero_var_terms <- character(0)
  if (isTRUE(all.equal(sd(blup_df$RandomIntercept), 0, tolerance = 1e-8))) zero_var_terms <- c(zero_var_terms, "RandomIntercept")
  if (isTRUE(all.equal(sd(blup_df$RandomSlope), 0, tolerance = 1e-8)))     zero_var_terms <- c(zero_var_terms, "RandomSlope")
  if (length(zero_var_terms) > 0) {
    cat(sprintf(
      "  WARNING: %s -- %s collapsed to an identical value (0) for EVERY student, even after the %s random-effects fit. This term carries NO between-student information for this construct. Its _z column is all-NaN and will be EXCLUDED from clustering below.\n",
      construct_label, paste(zero_var_terms, collapse = " and "),
      if (used_uncorrelated) "uncorrelated-fallback" else "correlated"
    ))
  }

  list(model = model, blup_df = blup_df, used_uncorrelated = used_uncorrelated, zero_var_terms = zero_var_terms)
}

SmallestClassPctFromLabels <- function(labels) {
  min(table(labels)) / length(labels) * 100
}

BootstrapClusterStability <- function(features_scaled, student_ids, k, n_boot, boot_frac) {
  n <- nrow(features_scaled)
  d_full <- dist(features_scaled)
  hc_full <- hclust(d_full, method = "ward.D2")
  orig_labels <- cutree(hc_full, k = k)
  names(orig_labels) <- student_ids

  jaccard_scores <- matrix(NA_real_, nrow = n_boot, ncol = k)

  for (b in seq_len(n_boot)) {
    keep_idx <- sample(seq_len(n), size = floor(boot_frac * n), replace = FALSE)
    sub_features <- features_scaled[keep_idx, , drop = FALSE]
    sub_ids <- student_ids[keep_idx]
    if (length(unique(orig_labels[sub_ids])) < k) next

    d_sub <- dist(sub_features)
    hc_sub <- hclust(d_sub, method = "ward.D2")
    sub_labels <- cutree(hc_sub, k = k)
    names(sub_labels) <- sub_ids

    for (orig_cluster in seq_len(k)) {
      orig_members <- names(orig_labels)[orig_labels == orig_cluster]
      orig_members_in_sub <- intersect(orig_members, sub_ids)
      if (length(orig_members_in_sub) == 0) next

      best_jaccard <- 0
      for (sub_cluster in seq_len(k)) {
        sub_members <- names(sub_labels)[sub_labels == sub_cluster]
        intersection <- length(intersect(orig_members_in_sub, sub_members))
        union_n <- length(union(orig_members_in_sub, sub_members))
        if (union_n > 0) best_jaccard <- max(best_jaccard, intersection / union_n)
      }
      jaccard_scores[b, orig_cluster] <- best_jaccard
    }
  }

  cluster_sizes <- table(orig_labels)
  per_cluster_mean <- colMeans(jaccard_scores, na.rm = TRUE)
  weighted_mean <- sum(per_cluster_mean * cluster_sizes[seq_len(k)], na.rm = TRUE) / sum(cluster_sizes)

  list(mean_jaccard = weighted_mean, per_cluster_jaccard = per_cluster_mean)
}


## ---------------------------------------------------------------------
## Main
## ---------------------------------------------------------------------

for (construct_label in names(constructs)) {
  construct_col <- constructs[[construct_label]]

  tryCatch({

  fit_result <- FitClassroomAdjustedGrowthModel(model_df, construct_col, construct_label)
  if (is.null(fit_result)) {
    cat(sprintf("\n#### Construct %s: skipping (no model converged). ####\n", construct_label))
    next
  }
  blup_df <- fit_result$blup_df

  blup_csv <- sprintf("data/processed/%s_blups_%s.csv", out_prefix, construct_label)
  write.csv(blup_df, blup_csv, row.names = FALSE)
  cat(sprintf("Wrote %s\n", blup_csv))

  fitted_trajectories <- tryCatch({
    day_grid <- seq(0, delta_day_threshold_max, by = 2)
    student_classroom <- blup_df %>% distinct(subj, StudentId, Classroom)
    grid_df <- merge(student_classroom, data.frame(delta_days = day_grid))
    grid_df$FittedY <- predict(fit_result$model, newdata = grid_df, re.form = NULL)
    grid_df[, c("StudentId", "Classroom", "delta_days", "FittedY")]
  }, error = function(e) {
    cat(sprintf("  Could not export fitted trajectories for %s: %s\n", construct_label, conditionMessage(e)))
    NULL
  })
  if (!is.null(fitted_trajectories)) {
    fitted_csv <- sprintf("data/processed/%s_fitted_trajectories_%s.csv", out_prefix, construct_label)
    write.csv(fitted_trajectories, fitted_csv, row.names = FALSE)
    cat(sprintf("Wrote %s\n", fitted_csv))
  }

  all_z_cols <- c("RandomIntercept_z", "RandomSlope_z")
  usable_z_cols <- setdiff(all_z_cols, paste0(fit_result$zero_var_terms, "_z"))
  if (length(usable_z_cols) < length(all_z_cols)) {
    cat(sprintf(
      "  Clustering %s on %d of %d intended dimensions (%s) -- see WARNING above.\n",
      construct_label, length(usable_z_cols), length(all_z_cols), paste(usable_z_cols, collapse = ", ")
    ))
  }
  if (length(usable_z_cols) == 0) {
    cat(sprintf("\n#### Construct %s: BOTH random-effect terms are singular -- no usable dimensions. Skipping clustering entirely. ####\n", construct_label))
    next
  }

  features_scaled <- as.matrix(blup_df[, usable_z_cols, drop = FALSE])
  rownames(features_scaled) <- blup_df$StudentId

  d_full <- dist(features_scaled)
  hc_full <- hclust(d_full, method = "ward.D2")

  dendro_path <- sprintf("results/%s_dendrogram_%s.pdf", out_prefix, construct_label)
  pdf(dendro_path, width = 10, height = 6)
  plot(hc_full, labels = FALSE, main = sprintf("%s: Ward's-linkage dendrogram (classroom-adjusted growth params, raw sum scores)", construct_label),
       xlab = "Students", sub = "")
  dev.off()
  cat(sprintf("Wrote %s\n", dendro_path))

  gap_result <- tryCatch(
    clusGap(features_scaled, FUN = function(x, k) list(cluster = cutree(hclust(dist(x), method = "ward.D2"), k = k)),
            K.max = k_max, B = 100, verbose = FALSE),
    error = function(e) {
      cat(sprintf("  clusGap() failed: %s\n", conditionMessage(e)))
      NULL
    }
  )

  quality_rows <- list()

  for (k in k_min:k_max) {
    labels <- cutree(hc_full, k = k)

    sil <- silhouette(labels, d_full)
    avg_sil <- mean(sil[, "sil_width"])

    gap_stat <- NA_real_
    gap_se   <- NA_real_
    if (!is.null(gap_result)) {
      gap_row <- gap_result$Tab[k, ]
      gap_stat <- as.numeric(gap_row["gap"])
      gap_se   <- as.numeric(gap_row["SE.sim"])
    }

    boot_stability <- BootstrapClusterStability(features_scaled, blup_df$StudentId, k, n_boot, boot_frac)

    grade_p <- NA_real_
    if ("FinalMath" %in% names(blup_df) && sum(!is.na(blup_df$FinalMath)) > k) {
      kw <- tryCatch(kruskal.test(blup_df$FinalMath, factor(labels)), error = function(e) NULL)
      if (!is.null(kw)) grade_p <- kw$p.value
    }

    quality_rows[[as.character(k)]] <- data.frame(
      NumClusters           = k,
      AvgSilhouette         = avg_sil,
      GapStat                = gap_stat,
      GapStatSE               = gap_se,
      MeanBootstrapJaccard     = boot_stability$mean_jaccard,
      SmallestClassPctN        = SmallestClassPctFromLabels(labels),
      GradeKruskalP_DO_NOT_USE_FOR_K_SELECTION = grade_p
    )

    assign_df <- data.frame(StudentId = blup_df$StudentId, Class = labels)
    assign_path <- sprintf("data/processed/%s_class_assignments_%s_k_%d.csv", out_prefix, construct_label, k)
    write.csv(assign_df, assign_path, row.names = FALSE)
    cat(sprintf("Wrote %s\n", assign_path))

    wide_list <- lapply(sort(unique(labels)), function(cl) blup_df$StudentId[labels == cl])
    max_len <- max(vapply(wide_list, length, integer(1)))
    wide_mat <- sapply(wide_list, function(v) c(v, rep(NA, max_len - length(v))))
    wide_df <- as.data.frame(wide_mat)
    colnames(wide_df) <- paste0("Cluster_", seq_along(wide_list) - 1)
    wide_path <- sprintf("data/processed/student_ids_per_cluster_%s_%s_k_%d.csv", out_prefix, construct_label, k)
    write.csv(wide_df, wide_path, row.names = FALSE, na = "")
    cat(sprintf("Wrote %s\n", wide_path))

  }

  quality_df <- do.call(rbind, quality_rows)
  quality_csv <- sprintf("data/processed/%s_quality_metrics_%s.csv", out_prefix, construct_label)
  write.csv(quality_df, quality_csv, row.names = FALSE)
  cat(sprintf("\nWrote %s\n", quality_csv))
  print(quality_df)

  }, error = function(e) {
    cat(sprintf(
      "\n#### Construct %s failed unexpectedly: %s -- skipping this construct, continuing with the rest. ####\n",
      construct_label, conditionMessage(e)
    ))
  })
}

cat("\nDone. growth_mixture_hierarchical_sumscore_quality_metrics_<construct>.csv files are picked up\n")
cat("automatically by plot_cluster_quality_metrics.py (same glob pattern as the other variants --\n")
cat("'hierarchical_sumscore' is just another variant name to that script). Look at AvgSilhouette,\n")
cat("the gap statistic, and especially MeanBootstrapJaccard (>~0.6-0.7 generally considered stable).\n")
cat("SmallestClassPctN tells you whether a K gives two SUBSTANTIAL groups. Do not pick K using\n")
cat("GradeKruskalP_DO_NOT_USE_FOR_K_SELECTION -- reported for the writeup only, per the same\n")
cat("K-selection discipline as every other clustering script in this project.\n")
