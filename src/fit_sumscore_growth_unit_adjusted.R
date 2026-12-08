## fit_sumscore_growth_unit_adjusted.R
##
## Extends fit_sumscore_growth_params_hierarchical_clusters.R's per-construct growth model to also
## account for which curriculum UNIT a student was on when each survey was taken -- per Brandon's
## 2026-09-18 point: since unit routing is individually adaptive (confirmed elsewhere in this
## project) and the per-unit heatmap analysis already showed specific units have their own
## systematic effects on situational motivation, a day-only trajectory model risks attributing
## unit-content effects to a smooth calendar-time trend. This is the same underlying data
## (sumscore_survey_trajectories_by_day.csv already has a Unit column, no new export needed) with
## one additional crossed random effect.
##
## Base model (unchanged):      y ~ delta_days * Classroom + (delta_days | subj)
## Extended model (this script): y ~ delta_days * Classroom + (delta_days | subj) + (1 | Unit)
##
## Random-INTERCEPT-only for Unit, not a fixed effect and not a random slope, per Brandon's decision
## on 2026-09-18: 177 distinct units, 73 of which have fewer than 10 observations, so fixed dummies
## per unit would be both unwieldy and poorly estimated for the sparse tail; a random intercept gives
## proper partial pooling. No unit-by-day random slope for now (that would ask whether the DAY TREND
## itself differs by unit, a bigger and harder-to-fit question, deferred unless there's a specific
## reason to expect it).
##
## What this script reports, per construct:
##   1. A likelihood-ratio test (refit both models with ML, since REML is not valid for comparing
##      nested models that differ in random-effects structure) for whether adding the Unit random
##      intercept significantly improves fit -- i.e., does unit content matter at all, once day/
##      classroom/student are already accounted for.
##   2. Variance components (day-model-adjusted): how much score variance is attributable to Unit vs.
##      Student (intercept + slope) vs. residual, once the extended model is fit.
##   3. Whether each student's RandomSlope (the "trajectory" RQ2 is built on) changes materially once
##      Unit is controlled for -- reported as the correlation between the old (day-only) and new
##      (unit-adjusted) RandomSlope/RandomIntercept estimates, plus the new BLUPs themselves so RQ2
##      can be rerun against them if this check reveals a meaningful difference.
##   4. Each unit's own random-intercept estimate (its typical pull on the score, controlling for
##      day/classroom/student) -- the unit-level output the per-unit heatmap was gesturing at,
##      now produced inside the same formal model as the day-based trajectory instead of sitting in
##      a separate, disconnected analysis.
##
## On Brandon's further idea (does the STUDENT modulate the unit effect -- i.e., are some students
## more reactive to unit content than others): a direct (1 | StudentId:Unit) interaction random
## effect is NOT separately identifiable here -- checked directly against the export: students see a
## median of ~14.7 distinct units each, and total observations (5457) divided by student count (370)
## is ~14.75, i.e. almost every student-unit pair is a single observation, so a per-cell interaction
## term would be aliased with residual error, not a meaningful variance component. The identifiable
## way to ask this question is a FOLLOW-UP step once this script's Unit BLUPs are in hand: treat each
## observation's Unit's own estimated effect as a person-level predictor and fit a random SLOPE on it
## by student (1 + UnitEffect | StudentId) -- do some students swing further than others when they hit
## a unit that's typically more/less motivating? That's a two-stage design (plugging in this script's
## estimated Unit effects as a predictor in a second model), which carries the same estimation-
## uncertainty-propagation caveat already flagged in this project's own two-stage-bias lit review
## (lit-review-twostage-bias-and-assistments-2026-09-17.md) -- worth doing, but as an explicit next
## step once this script's output is reviewed, not bundled into this one.
##
## Input: sumscore_survey_trajectories_by_day.csv (same file as the base script; Unit column already
## present, no new export needed).
##
## Output naming ("unit_adjusted" variant, kept separate from the base "hierarchical_sumscore" run so
## both remain available side by side):
##   growth_unit_adjusted_lrt_and_variance_components.csv   (one row per construct)
##   growth_unit_adjusted_blups_<construct>.csv             (per-student, unit-adjusted BLUPs)
##   growth_unit_adjusted_unit_effects_<construct>.csv      (per-unit random intercepts)

library(dplyr)
library(tidyr)
library(lme4)      # install.packages("lme4") if not already installed

set.seed(42)

## ---------------------------------------------------------------------
## Config (identical eligibility criteria to the base script, so results are directly comparable)
## ---------------------------------------------------------------------

raw_trajectories_csv <- "data/processed/sumscore_survey_trajectories_by_day.csv"

constructs <- c(
  SelfEff = "SumSelfeff",
  MAP     = "SumAgo.map",   # read.csv() mangles "SumAgo-map" -> "SumAgo.map"
  PAP     = "SumAgo.pap",
  PAV     = "SumAgo.pav"
)

delta_day_threshold_min <- 5
delta_day_threshold_max <- 50
min_obs_per_student     <- 3
min_obs_per_unit        <- 2   # a unit seen only once anywhere can't inform a random intercept

out_prefix <- "growth_unit_adjusted"

## ---------------------------------------------------------------------
## Load + filter raw trajectories
## ---------------------------------------------------------------------

raw_df <- read.csv(raw_trajectories_csv, stringsAsFactors = FALSE) %>%
  mutate(
    StudentId  = as.character(StudentId),
    delta_days = as.numeric(delta_days),
    Unit       = ifelse(is.na(Unit) | Unit == "", "UnknownUnit", Unit),
    Classroom  = ifelse(is.na(Classroom) | Classroom == "", "Unknown", Classroom)
  ) %>%
  filter(delta_days >= 0, delta_days <= delta_day_threshold_max)

student_obs_summary <- raw_df %>%
  group_by(StudentId) %>%
  summarise(max_day = max(delta_days), n_obs = n(), .groups = "drop")

eligible_students <- student_obs_summary %>%
  filter(max_day >= delta_day_threshold_min, n_obs >= min_obs_per_student) %>%
  pull(StudentId)

cat(sprintf(
  "Eligible students (same criteria as the base day-only model): %d (of %d total)\n",
  length(eligible_students), n_distinct(raw_df$StudentId)
))

model_df <- raw_df %>% filter(StudentId %in% eligible_students)

id_map <- model_df %>% distinct(StudentId) %>% mutate(subj = row_number())
model_df <- model_df %>% left_join(id_map, by = "StudentId")

unit_counts <- model_df %>% count(Unit, sort = TRUE)
cat(sprintf("Distinct units among eligible students' observations: %d\n", nrow(unit_counts)))
cat(sprintf("Units with < %d observations: %d (still included -- random-effect partial pooling handles sparsity; not dropped)\n",
            min_obs_per_unit, sum(unit_counts$n < min_obs_per_unit)))

## ---------------------------------------------------------------------
## Helper: extract subject BLUPs (same logic as the base script)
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

ExtractUnitBLUPs <- function(model) {
  re_list <- ranef(model)
  unit_entries <- re_list[names(re_list) == "Unit"]
  if (length(unit_entries) != 1) {
    stop("ranef(model) has no single 'Unit' grouping-factor entry -- unexpected model structure.")
  }
  re <- unit_entries[[1]]
  data.frame(Unit = rownames(re), UnitRandomIntercept = re[["(Intercept)"]])
}

FitBothModels <- function(df, construct_col, construct_label) {
  d <- df %>%
    filter(!is.na(.data[[construct_col]])) %>%
    transmute(subj, StudentId, delta_days, Classroom = factor(Classroom), Unit = factor(Unit),
              y = as.numeric(.data[[construct_col]])) %>%
    as.data.frame()

  cat(sprintf(
    "\n#### Construct: %s (n_obs=%d, n_students=%d, n_units=%d) ####\n",
    construct_label, nrow(d), n_distinct(d$subj), n_distinct(d$Unit)
  ))

  ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

  FitWithFallback <- function(formula_corr, formula_uncorr, reml) {
    fit <- tryCatch(
      lmer(formula_corr, data = d, REML = reml, control = ctrl),
      error = function(e) { cat(sprintf("  Correlated fit failed: %s\n", conditionMessage(e))); NULL }
    )
    used_uncorrelated <- FALSE
    if (is.null(fit) || isSingular(fit, tol = 1e-4)) {
      if (!is.null(fit)) cat("  Correlated random-effects fit was singular -- refitting with uncorrelated subj intercept/slope.\n")
      fit <- tryCatch(
        lmer(formula_uncorr, data = d, REML = reml, control = ctrl),
        error = function(e) { cat(sprintf("  Uncorrelated fit also failed: %s\n", conditionMessage(e))); NULL }
      )
      used_uncorrelated <- TRUE
    }
    list(model = fit, used_uncorrelated = used_uncorrelated)
  }

  ## ML fits (REML=FALSE) for the likelihood-ratio test -- REML is not valid for comparing nested
  ## models that differ in random-effects structure.
  base_ml <- FitWithFallback(
    y ~ delta_days * Classroom + (delta_days | subj),
    y ~ delta_days * Classroom + (delta_days || subj),
    reml = FALSE
  )
  ext_ml <- FitWithFallback(
    y ~ delta_days * Classroom + (delta_days | subj) + (1 | Unit),
    y ~ delta_days * Classroom + (delta_days || subj) + (1 | Unit),
    reml = FALSE
  )

  lrt <- NULL
  if (!is.null(base_ml$model) && !is.null(ext_ml$model)) {
    lrt <- tryCatch(anova(base_ml$model, ext_ml$model), error = function(e) {
      cat(sprintf("  LRT failed: %s\n", conditionMessage(e))); NULL
    })
  }

  ## REML fit of the extended model for the actual BLUPs to report/export (REML is preferred for
  ## unbiased variance-component and random-effect estimates once the model structure is fixed).
  ext_reml <- FitWithFallback(
    y ~ delta_days * Classroom + (delta_days | subj) + (1 | Unit),
    y ~ delta_days * Classroom + (delta_days || subj) + (1 | Unit),
    reml = TRUE
  )
  base_reml <- FitWithFallback(
    y ~ delta_days * Classroom + (delta_days | subj),
    y ~ delta_days * Classroom + (delta_days || subj),
    reml = TRUE
  )

  list(base_ml = base_ml$model, ext_ml = ext_ml$model, lrt = lrt,
       ext_reml = ext_reml$model, base_reml = base_reml$model, d = d)
}

## ---------------------------------------------------------------------
## Main
## ---------------------------------------------------------------------

summary_rows <- list()

for (construct_label in names(constructs)) {
  construct_col <- constructs[[construct_label]]

  tryCatch({

  fits <- FitBothModels(model_df, construct_col, construct_label)

  if (is.null(fits$ext_reml) || is.null(fits$base_reml)) {
    cat(sprintf("\n#### Construct %s: skipping (a model failed to converge). ####\n", construct_label))
    next
  }

  ## --- LRT ---
  lrt_p <- NA_real_
  lrt_chisq <- NA_real_
  lrt_df <- NA_real_
  if (!is.null(fits$lrt)) {
    print(fits$lrt)
    lrt_chisq <- fits$lrt$Chisq[2]
    lrt_df    <- fits$lrt$`Chi Df`[2]
    lrt_p     <- fits$lrt$`Pr(>Chisq)`[2]
  }

  ## --- Variance components from the extended REML model ---
  vc <- as.data.frame(VarCorr(fits$ext_reml))
  cat("\nVariance components (extended, unit-adjusted model):\n")
  print(vc[, c("grp", "var1", "var2", "vcov")])

  unit_var <- vc$vcov[vc$grp == "Unit" & vc$var1 == "(Intercept)" & is.na(vc$var2)]
  subj_intercept_var <- vc$vcov[vc$grp == "subj" & vc$var1 == "(Intercept)" & is.na(vc$var2)]
  subj_slope_var <- vc$vcov[vc$grp == "subj" & vc$var1 == "delta_days" & is.na(vc$var2)]
  residual_var <- vc$vcov[vc$grp == "Residual"]
  total_var <- sum(unit_var, subj_intercept_var, subj_slope_var, residual_var, na.rm = TRUE)

  ## --- Compare old (day-only) vs. new (unit-adjusted) subject BLUPs ---
  old_blups <- ExtractSubjectBLUPs(fits$base_reml)
  new_blups <- ExtractSubjectBLUPs(fits$ext_reml)
  cmp <- old_blups %>%
    rename(RandomIntercept_old = RandomIntercept, RandomSlope_old = RandomSlope) %>%
    inner_join(
      new_blups %>% rename(RandomIntercept_new = RandomIntercept, RandomSlope_new = RandomSlope),
      by = "subj"
    )
  corr_intercept <- cor(cmp$RandomIntercept_old, cmp$RandomIntercept_new, use = "complete.obs")
  corr_slope     <- cor(cmp$RandomSlope_old, cmp$RandomSlope_new, use = "complete.obs")
  cat(sprintf("\nOld-vs-new BLUP correlation -- RandomIntercept: %.4f, RandomSlope (the RQ2 trajectory term): %.4f\n",
              corr_intercept, corr_slope))

  ## --- Export updated (unit-adjusted) student BLUPs, with StudentId/Classroom/FinalMath attached,
  ## matching the base script's blup CSV shape so RQ2 scripts can point at this file if needed ---
  classroom_lookup <- fits$d %>% distinct(subj, StudentId, Classroom)
  new_blup_df <- new_blups %>% left_join(classroom_lookup, by = "subj")
  if ("FinalMath" %in% names(model_df)) {
    grade_lookup <- model_df %>% distinct(StudentId, FinalMath)
    new_blup_df <- new_blup_df %>% left_join(grade_lookup, by = "StudentId")
  }
  new_blup_df$RandomIntercept_z <- as.numeric(scale(new_blup_df$RandomIntercept))
  new_blup_df$RandomSlope_z     <- as.numeric(scale(new_blup_df$RandomSlope))
  new_blup_df <- new_blup_df %>% select(subj, StudentId, Classroom, RandomIntercept, RandomSlope,
                                         FinalMath, RandomIntercept_z, RandomSlope_z)
  blup_csv <- sprintf("data/processed/%s_blups_%s.csv", out_prefix, construct_label)
  write.csv(new_blup_df, blup_csv, row.names = FALSE)
  cat(sprintf("Wrote %s\n", blup_csv))

  ## --- Export per-unit random effects (the formal-model version of the heatmap) ---
  unit_blups <- ExtractUnitBLUPs(fits$ext_reml) %>%
    left_join(unit_counts, by = "Unit") %>%
    rename(NObs = n) %>%
    arrange(desc(abs(UnitRandomIntercept)))
  unit_csv <- sprintf("results/%s_unit_effects_%s.csv", out_prefix, construct_label)
  write.csv(unit_blups, unit_csv, row.names = FALSE)
  cat(sprintf("Wrote %s (top 5 units by |effect|):\n", unit_csv))
  print(head(unit_blups, 5))

  summary_rows[[construct_label]] <- data.frame(
    Construct = construct_label,
    LRT_Chisq = lrt_chisq, LRT_Df = lrt_df, LRT_p = lrt_p,
    UnitVariance = unit_var, SubjInterceptVariance = subj_intercept_var,
    SubjSlopeVariance = subj_slope_var, ResidualVariance = residual_var,
    UnitVariancePctOfTotal = 100 * unit_var / total_var,
    CorrOldNewRandomIntercept = corr_intercept,
    CorrOldNewRandomSlope = corr_slope
  )

  }, error = function(e) {
    cat(sprintf(
      "\n#### Construct %s failed unexpectedly: %s -- skipping this construct, continuing with the rest. ####\n",
      construct_label, conditionMessage(e)
    ))
  })
}

if (length(summary_rows) > 0) {
  summary_df <- do.call(rbind, summary_rows)
  summary_csv <- sprintf("results/%s_lrt_and_variance_components.csv", out_prefix)
  write.csv(summary_df, summary_csv, row.names = FALSE)
  cat(sprintf("\nWrote %s\n", summary_csv))
  print(summary_df)
} else {
  cat("\nNo construct produced usable results.\n")
}

cat("\nDone. Read LRT_p per construct first: p < .05 means unit content matters even after day/\n")
cat("classroom/student are accounted for. UnitVariancePctOfTotal says how much of the total\n")
cat("variance that is. CorrOldNewRandomSlope close to 1 means the RQ2 trajectory (slope) result is\n")
cat("robust to controlling for unit; well below 1 means it should be rechecked against these new\n")
cat("growth_unit_adjusted_blups_<construct>.csv files instead of the day-only ones.\n")
