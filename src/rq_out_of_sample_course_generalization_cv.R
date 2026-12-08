## rq_out_of_sample_course_generalization_cv.R
##
## Implements the "Out-of-Sample Validation" subsection of the manuscript (Section
## \ref{sec:oos_validation} in lak_2026.tex / the corresponding section in the live artifact):
## six cross-validation designs testing whether trajectory's incremental predictive value
## (Model B: FinalMath ~ Baseline_z's + Slope_z's) over baseline alone (Model A: FinalMath ~
## Baseline_z's) generalizes to held-out students, including across course contexts.
##
## WHY THIS SCRIPT EXISTS: after an exhaustive search of every R/Python file in this project
## (60 files), no script implementing this analysis could be found. The reported numbers in
## lak_2026.tex / the live manuscript (N=228 full-sample LOSO; N=135 course-labeled subsample;
## family breakdown 66/52/17; seeded and learning-curve follow-ups) are almost certainly stale,
## unconverted content carried over from the original CFA-latent-score-era draft, never rebuilt
## on the corrected raw-sum-score pipeline. This script rebuilds the analysis from scratch on
## that corrected pipeline (the same growth_mixture_hierarchical_sumscore_* / sumscore_survey_
## trajectories_by_day.csv inputs behind the paper's current, code-verified RQ1/RQ2 in-sample
## results), and is the direct answer to a co-author question about this design:
##
##   Q1: Were growth models also refit within each training fold, or was only the final
##       standardization (z-scoring) done on training data?
##   A1: The growth-curve model (y ~ delta_days * Classroom + (delta_days | StudentId), fit
##       per construct, identical spec to fit_sumscore_growth_params_hierarchical_clusters.R)
##       is refit from scratch on ONLY the training-fold students' longitudinal survey rows,
##       inside every single fold of every design below (see FitGrowthModelOnTraining()).
##       Standardization of both baseline and trajectory scores is ALSO computed from
##       training-fold statistics only (see ScoreFold()'s train_mask block). Neither the growth
##       model's fixed effects/variance components nor the z-scoring means/SDs ever see a
##       held-out student's data.
##
##   Q2: How were held-out students' trajectory scores obtained?
##   A2: A held-out student's random-effect deviation (BLUP) is not defined by a model that
##       never saw their data as a fitting observation -- ranef() has no entry for them. Two
##       options exist: (a) treat their deviation as 0 (population-average / classroom-only
##       prediction), or (b) use the training-fold model's fixed effects, random-effect
##       covariance matrix, and residual variance (all training-only) together with the
##       held-out student's OWN already-observed survey occasions (data they have, just
##       excluded from fitting the population model) to compute a genuine personalized estimate
##       via the standard mixed-model-equations / empirical-Bayes predictor (Henderson 1950;
##       Robinson 1991, "That BLUP is a Good Thing"). Option (a) was floated first and rejected
##       here: since ranef deviations are by construction orthogonal to the fixed Classroom
##       effect, option (a) gives EVERY held-out student in a fold an IDENTICAL (constant)
##       trajectory z-score, which would make Model B's held-out predictions differ from Model
##       A's by nothing but a fixed shift -- a degenerate, uninformative test of whether
##       individual trajectory differences generalize. Option (b), implemented below in
##       ScoreHeldOutStudents(), avoids that degeneracy while introducing no leakage: the
##       held-out student's data never touches beta_hat, D_hat, or sigma2_hat (all estimated
##       from training students only) -- it is only used, after the fact, to locate that
##       specific student's own conditional mode given those training-derived parameters. This
##       is mathematically identical to what a deployed system would do with a new student's
##       accumulating survey responses.
##
##   Q3: How were unseen classroom levels handled?
##   A3: Classroom enters the growth model as a FIXED effect (main effect + interaction with
##       delta_days), not a random effect, so a training fold that omits a classroom level
##       entirely (guaranteed, by construction, for the held-out family in every leave-one-
##       course-out design) has no fixed-effect coefficient for it, and lme4::predict()/model
##       .matrix() will error on a genuinely new factor level in a fixed effect (this is NOT
##       the same situation `allow.new.levels` addresses, which is only for random-effect
##       grouping factors). The fix applied here (see ScoreHeldOutStudents(), just after
##       `train_levels <-`): any classroom level absent from a given training fold is recoded
##       to "Unknown" before scoring, i.e. held-out students from an entirely-excluded course
##       are treated exactly like the ~56-61% of the sample whose classroom could never be
##       resolved in the first place. This is a conservative choice -- it should bias AGAINST,
##       not toward, detecting cross-course generalization, since it discards whatever classroom
##       -specific fixed effect the held-out course would otherwise contribute.
##
## Inputs: sumscore_survey_trajectories_by_day.csv (same file fit_sumscore_growth_params_
## hierarchical_clusters.R reads; already carries FinalMath and Classroom per row, so no
## separate xlsx merge is needed here). Eligibility thresholds below are copied verbatim from
## that script so this analysis sample matches the one behind the paper's current in-sample
## RQ1/RQ2 numbers (N=228 joint sample) -- the printed sanity checks near the top of Main are
## there specifically so a mismatch is caught immediately rather than discovered downstream.
##
## Output: rq_out_of_sample_cv_results.csv (one row per design / sub-condition), plus console
## output for every stage's N so it can be checked by eye against the manuscript's Table
## \ref{tab:oos_summary} and the 66/52/17 family breakdown.
##
## ASSUMPTIONS THE ORIGINAL (missing) SCRIPT COULD NOT CONFIRM -- flagged explicitly so Brandon
## can correct any of these against memory of the original design before the numbers are quoted:
##   - K for random/course-stratified/tertile-stratified K-fold designs: no K is stated in
##     lak_2026.tex's methods text. Set to K_FOLDS below (default 5, since the course-labeled
##     subsample is only ~135 students split three ways).
##   - Which construct's (or combination of constructs') trajectory tertile the "K-fold,
##     stratified by course x tertile" design stratifies on: not stated. Uses the mean of the
##     four constructs' full-sample RandomSlope_z (from the existing growth_mixture_
##     hierarchical_sumscore_blups_*.csv files, read ONLY for stratification, never for scoring)
##     if those files are present; otherwise falls back to SelfEff alone. See BuildTertiles().
##   - Seed fractions swept for the seeded leave-one-course-out design and training fractions
##     swept for the learning-curve design: the manuscript text gives only two illustrative
##     points for each (0%/50% seeded; 25%/100% training-fraction). SEED_FRACTIONS and
##     LEARNING_CURVE_FRACTIONS below sweep a slightly finer grid that includes those endpoints.
##   - Number of repeats for every randomized design (random K-fold, stratified K-fold, tertile
##     design, seeded LOCO, learning curve): not stated by the original text. N_REPEATS below
##     (default 10) averages the pooled out-of-sample R^2 across that many independent random
##     splits/subsamples, both for stability and so a single unlucky split doesn't drive the
##     reported number.
##
## Runtime note: leave-one-student-out refits a growth model (per construct) separately for
## EVERY held-out student (~228 x 4 = ~900 lmer() calls just for that one design); the full
## script likely takes tens of minutes. Progress is printed per design/repeat so it's clear
## it hasn't hung.

library(dplyr)
library(tidyr)
library(lme4)

set.seed(2027)

## ---------------------------------------------------------------------
## Config -- eligibility + growth-model spec copied verbatim from
## fit_sumscore_growth_params_hierarchical_clusters.R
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
min_obs_per_student     <- 3   # NOT 5 -- see 2026-09-28 update below. This is the threshold that
                                # ACTUALLY reproduces the manuscript's reported RQ1/RQ2 numbers
                                # (confirmed by an exact rerun: N=228, R2=.0499, F(4,223)=2.9277,
                                # p=.02181, matching the paper to four decimal places) and the
                                # Out-of-Sample Validation section's family breakdown (Math8=17
                                # only appears under min_obs=3, never under min_obs=5). The
                                # manuscript's Methods text currently says "≥ 5 responses",
                                # which does not match what was actually run to produce its own
                                # reported results -- that text needs to be corrected to "≥ 3",
                                # not the other way around. An earlier version of this script used
                                # 5 (to match that stale Methods text) and could not reconcile with
                                # either the RQ1 joint N=228 or the Math8=17 family count; both
                                # reconcile exactly under 3.

K_FOLDS                 <- 5
N_REPEATS               <- 10
SEED_FRACTIONS          <- c(0, 0.10, 0.25, 0.50)
LEARNING_CURVE_FRACTIONS<- c(0.25, 0.50, 0.75, 1.00)

existing_blup_csv_template <- "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"  # stratification only
out_csv <- "results/rq_out_of_sample_cv_results.csv"


## ---------------------------------------------------------------------
## Load + build the analysis sample (mirrors fit_sumscore_growth_params_hierarchical_clusters.R)
## ---------------------------------------------------------------------

raw_df <- read.csv(raw_trajectories_csv, stringsAsFactors = FALSE) %>%
  mutate(
    StudentId  = as.character(StudentId),
    delta_days = as.numeric(delta_days),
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
  "Eligible students (pooled across constructs, matches growth-model script): %d of %d total\n",
  length(eligible_students), n_distinct(raw_df$StudentId)
))

model_df <- raw_df %>% filter(StudentId %in% eligible_students)

BuildBaseline <- function(df, col) {
  df %>%
    filter(!is.na(.data[[col]])) %>%
    arrange(StudentId, delta_days) %>%
    group_by(StudentId) %>%
    slice(1) %>%
    ungroup() %>%
    transmute(StudentId, Baseline = as.numeric(.data[[col]]))
}

## FirstNonNA/FirstKnownClassroom, not distinct()+slice(1): a student can have FinalMath as NA on
## some rows and their real grade on others (however that got merged into sumscore_survey_
## trajectories_by_day.csv upstream), and distinct(StudentId, FinalMath, Classroom) %>% slice(1)
## picks an arbitrary one of those rows -- which, empirically, threw away 67 of 233 students'
## real grades and produced a joint sample of N=166 instead of the confirmed N=228 (see the
## diagnostic block below: per-construct baseline availability matches the canonical BLUP files
## exactly, 233/233, so the gap was entirely here, not in construct availability). Taking each
## student's first NON-missing FinalMath value fixes this without changing anything else.
FirstNonNA <- function(x) { x <- x[!is.na(x)]; if (length(x) == 0) NA else x[1] }
FirstKnownClassroom <- function(x) { known <- x[!is.na(x) & x != "Unknown"]; if (length(known) == 0) "Unknown" else known[1] }

grade_classroom_lookup <- model_df %>%
  group_by(StudentId) %>%
  summarise(FinalMath = FirstNonNA(FinalMath), Classroom = FirstKnownClassroom(Classroom), .groups = "drop")

baseline_list <- lapply(names(constructs), function(cl) {
  b <- BuildBaseline(model_df, constructs[[cl]])
  names(b)[names(b) == "Baseline"] <- paste0("Baseline_", cl)
  b
})
joint_baseline <- Reduce(function(a, b) inner_join(a, b, by = "StudentId"), baseline_list)

joint_df <- joint_baseline %>%
  inner_join(grade_classroom_lookup, by = "StudentId") %>%
  filter(!is.na(FinalMath)) %>%
  distinct(StudentId, .keep_all = TRUE)

cat(sprintf(
  "Joint (all 4 constructs + grade) analysis sample for full-sample designs: N=%d\n",
  nrow(joint_df)
))

## Diagnostic: if joint_df's N doesn't reconcile with the paper's already-confirmed N=228,
## this pinpoints WHERE the two computations diverge -- per-construct baseline availability
## (computed here from model_df) vs. the EXISTING, already-confirmed growth_mixture_
## hierarchical_sumscore_blups_*.csv files sitting in this same folder (produced by
## fit_sumscore_growth_params_hierarchical_clusters.R, the script behind the paper's current
## RQ1/RQ2 in-sample numbers), plus whether FinalMath itself is the bottleneck.
cat(sprintf("  FinalMath missing among the %d eligible students: %d\n",
            length(eligible_students), sum(is.na(grade_classroom_lookup$FinalMath))))
for (cl in names(constructs)) {
  mine_ids <- BuildBaseline(model_df, constructs[[cl]])$StudentId
  existing_path <- sprintf(existing_blup_csv_template, cl)
  if (file.exists(existing_path)) {
    existing_ids <- unique(read.csv(existing_path, colClasses = c(StudentId = "character"))$StudentId)
    cat(sprintf(
      "  %-8s: my-baseline-availability N=%d | canonical-BLUP-file N=%d | overlap=%d | mine-only=%d | canonical-only=%d\n",
      cl, length(mine_ids), length(existing_ids),
      length(intersect(mine_ids, existing_ids)),
      length(setdiff(mine_ids, existing_ids)), length(setdiff(existing_ids, mine_ids))
    ))
  } else {
    cat(sprintf("  %-8s: no existing canonical BLUP file found at %s to compare against.\n", cl, existing_path))
  }
}
cat("  Sanity check: compare this to the paper's reported RQ1 joint N=228 before trusting\n")
cat("  anything downstream. A large mismatch means something upstream of this script\n")
cat("  (eligibility thresholds, the baseline definition, or the raw CSV itself) has drifted.\n\n")

CourseFamily <- function(classroom) {
  case_when(
    classroom %in% c("Pre. Algebra 7", "Alg I", "Alg. Concepts 1A") ~ "Algebra",
    classroom == "Geometry" ~ "Geometry",
    classroom == "Math 8"   ~ "Math8",
    TRUE ~ NA_character_
  )
}
joint_df$CourseFamily <- CourseFamily(joint_df$Classroom)
course_labeled_df <- joint_df %>% filter(!is.na(CourseFamily))

cat(sprintf("Course-labeled subsample (course-stratified designs): N=%d\n", nrow(course_labeled_df)))
print(table(course_labeled_df$CourseFamily))
cat("  Sanity check: compare to the paper's reported N=135 and family breakdown 66/52/17.\n")
min_family_n <- min(table(course_labeled_df$CourseFamily))
if (min_family_n < 10) {
  cat(sprintf(
    "  WARNING: the smallest course family has only %d students under the current min_obs_per_student=%d\n",
    min_family_n, min_obs_per_student
  ))
  cat("  threshold. Leave-one-course-out / seeded / learning-curve results for that family will be\n")
  cat("  very low-powered and should be reported with that caveat.\n")
}
cat("\n")


## ---------------------------------------------------------------------
## In-sample sanity check (no CV at all) -- should closely reproduce the paper's already
## code-verified RQ1/RQ2 joint in-sample numbers (N=228, R2=.05, F(4,223)=2.93, p=.022 for
## Model A). If it doesn't, stop here and reconcile before trusting the CV numbers below.
## ---------------------------------------------------------------------

InSampleBlups <- function(sample_ids) {
  # Fits each construct's growth model ONCE on the full sample_ids (no held-out students),
  # purely as a same-pipeline sanity check against the paper's already-confirmed in-sample
  # result -- not used anywhere in the CV designs below.
  out <- NULL
  for (cl in names(constructs)) {
    construct_col <- constructs[[cl]]
    d <- model_df %>%
      filter(StudentId %in% sample_ids, !is.na(.data[[construct_col]])) %>%
      transmute(StudentId, delta_days, Classroom = factor(Classroom), y = as.numeric(.data[[construct_col]]))
    ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
    fit <- tryCatch(
      lmer(y ~ delta_days * Classroom + (delta_days | StudentId), data = d, REML = TRUE, control = ctrl),
      error = function(e) NULL
    )
    if (is.null(fit) || isSingular(fit, tol = 1e-4)) {
      fit <- tryCatch(
        lmer(y ~ delta_days * Classroom + (delta_days || StudentId), data = d, REML = TRUE, control = ctrl),
        error = function(e) NULL
      )
    }
    if (is.null(fit)) { cat(sprintf("  In-sample sanity check: %s did not converge.\n", cl)); next }
    re <- ranef(fit)$StudentId
    scored <- data.frame(StudentId = rownames(re), Slope = re[["delta_days"]])
    names(scored)[names(scored) == "Slope"] <- paste0("Slope_", cl)
    out <- if (is.null(out)) scored else full_join(out, scored, by = "StudentId")
  }
  out
}

cat("Running in-sample sanity check (fits each construct's growth model once on the full\n")
cat("joint sample, no held-out students, no CV) ...\n")
insample_slopes <- InSampleBlups(joint_df$StudentId)
insample_df <- joint_df %>% left_join(insample_slopes, by = "StudentId")

ZScore <- function(x) (x - mean(x, na.rm = TRUE)) / sd(x, na.rm = TRUE)
for (cl in names(constructs)) {
  insample_df[[paste0("Baseline_", cl, "_z")]] <- ZScore(insample_df[[paste0("Baseline_", cl)]])
  insample_df[[paste0("Slope_", cl, "_z")]]    <- ZScore(insample_df[[paste0("Slope_", cl)]])
}
baseline_z_cols <- paste0("Baseline_", names(constructs), "_z")
slope_z_cols    <- paste0("Slope_", names(constructs), "_z")
insample_cc <- insample_df %>% filter(if_all(all_of(c("FinalMath", baseline_z_cols, slope_z_cols)), ~ !is.na(.)))

mA_insample <- lm(as.formula(paste("FinalMath ~", paste(baseline_z_cols, collapse = " + "))), data = insample_cc)
mB_insample <- lm(as.formula(paste("FinalMath ~", paste(c(baseline_z_cols, slope_z_cols), collapse = " + "))), data = insample_cc)

cat(sprintf(
  "In-sample sanity check: Model A N=%d, R2=%.4f, F(%d,%d)=%.3f, p=%.4f\n",
  nrow(insample_cc), summary(mA_insample)$r.squared,
  summary(mA_insample)$fstatistic[2], summary(mA_insample)$fstatistic[3],
  summary(mA_insample)$fstatistic[1],
  pf(summary(mA_insample)$fstatistic[1], summary(mA_insample)$fstatistic[2],
     summary(mA_insample)$fstatistic[3], lower.tail = FALSE)
))
cat("  Compare directly to the paper's reported N=228, R2=.05, F(4,223)=2.93, p=.022.\n\n")


## ---------------------------------------------------------------------
## Core fold-scoring machinery
## ---------------------------------------------------------------------

FitGrowthModelOnTraining <- function(train_student_ids, construct_col) {
  d <- model_df %>%
    filter(StudentId %in% train_student_ids, !is.na(.data[[construct_col]])) %>%
    transmute(StudentId, delta_days, Classroom = factor(Classroom), y = as.numeric(.data[[construct_col]]))
  ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
  fit <- tryCatch(
    lmer(y ~ delta_days * Classroom + (delta_days | StudentId), data = d, REML = TRUE, control = ctrl),
    error = function(e) NULL
  )
  if (is.null(fit) || isSingular(fit, tol = 1e-4)) {
    fit <- tryCatch(
      lmer(y ~ delta_days * Classroom + (delta_days || StudentId), data = d, REML = TRUE, control = ctrl),
      error = function(e) NULL
    )
  }
  if (is.null(fit)) {
    cat(sprintf(
      "    [FitGrowthModelOnTraining] %s: BOTH fits failed on %d training students (%d rows); classroom counts: %s\n",
      construct_col, n_distinct(d$StudentId), nrow(d),
      paste(sprintf("%s=%d", names(table(d$Classroom)), table(d$Classroom)), collapse = ", ")
    ))
  }
  fit
}

ScoreTrainingStudents <- function(fit) {
  if (is.null(fit)) return(NULL)
  re <- ranef(fit)$StudentId
  data.frame(StudentId = rownames(re), RandomIntercept = re[["(Intercept)"]], RandomSlope = re[["delta_days"]])
}

## Out-of-sample scoring for held-out students -- see the header comment (Q2/Q3) for the full
## rationale. Uses ONLY training-derived beta_hat/D_hat/sigma2_hat, applied to the held-out
## student's own already-observed rows.
ScoreHeldOutStudents <- function(fit, test_student_ids, construct_col) {
  if (is.null(fit)) return(NULL)
  train_levels <- levels(fit@frame$Classroom)
  beta_hat <- fixef(fit)

  ## Build D_hat (2x2 StudentId random-effect covariance: Intercept, delta_days) robustly
  ## against BOTH fallback branches of FitGrowthModelOnTraining(). The correlated syntax
  ## (delta_days | StudentId) produces ONE VarCorr term named "StudentId", a proper 2x2 matrix
  ## -- VarCorr(fit)$StudentId used to grab that directly. But the singular-fit fallback,
  ## (delta_days || StudentId), expands to TWO separate random-effect terms -- (1 | StudentId)
  ## and (0 + delta_days | StudentId) -- that are BOTH named "StudentId" in VarCorr(fit)'s list.
  ## R's `$` on a list with duplicate names silently returns only the FIRST match, so the old
  ## `VarCorr(fit)$StudentId` collapsed to a 1x1 (Intercept-only) matrix whenever the fallback
  ## fit was used, and matrix(as.numeric(.), nrow=2, ncol=2) then recycled that single number
  ## into all 4 cells -- a wrong, silently-corrupted D_hat feeding the EB predictor for exactly
  ## the folds that already had convergence trouble (the frequent "boundary (singular) fit"
  ## warnings during this run, especially in Designs 3/4/6/7). Fixed by summing every
  ## "StudentId"-named term into the right cells of a 2x2 matrix by matching each term's own
  ## dimnames, which is correct whether there is one 2x2 term or two 1x1 terms (off-diagonal
  ## implicitly 0 for the uncorrelated case, which is exactly right).
  vc_list <- VarCorr(fit)
  student_terms <- vc_list[names(vc_list) == "StudentId"]
  D_hat <- matrix(0, nrow = 2, ncol = 2,
                   dimnames = list(c("(Intercept)", "delta_days"), c("(Intercept)", "delta_days")))
  for (term_mat in student_terms) {
    d <- dim(term_mat)
    idx <- match(rownames(term_mat), rownames(D_hat))
    D_hat[idx, idx] <- D_hat[idx, idx] + matrix(as.numeric(term_mat), nrow = d[1], ncol = d[2])
  }
  sigma2_hat <- sigma(fit)^2
  form_fixed <- delete.response(terms(fit))

  test_d <- model_df %>%
    filter(StudentId %in% test_student_ids, !is.na(.data[[construct_col]])) %>%
    transmute(StudentId, delta_days, Classroom = as.character(Classroom), y = as.numeric(.data[[construct_col]]))

  ## Recode any classroom level unseen in this training fold to a level that DOES exist in
  ## train_levels, so model.matrix() can score it against the training fold's fitted
  ## coefficients. Prefer "Unknown" (matches Q3's stated rationale: treat these students like
  ## the ~56-61% of the sample whose classroom could never be resolved) when "Unknown" is
  ## itself a training-fold level. BUT: course_labeled_df (used by Designs 5/6/7) contains, by
  ## construction, ONLY the three labeled course families -- no "Unknown"-classroom student is
  ## ever in a leave-one-course-out training fold, so train_levels never contains "Unknown"
  ## there. The previous version always recoded to "Unknown" and then did
  ## factor(test_d$Classroom, levels = train_levels), which silently turned every held-out
  ## student's Classroom into NA whenever "Unknown" wasn't a training level -- and
  ## anyNA(di$Classroom) below then dropped every single one of them. That is what produced the
  ## universal N=0 results for Design 5, Design 6 at seed=0%, and all of Design 7 in the first
  ## full run of this script. Falling back to train_levels[1] (the fitted model's reference/
  ## baseline Classroom level under treatment contrasts) is the correct generalization: scoring
  ## against the reference level is exactly what "no usable classroom information" reduces to
  ## in this parameterization.
  fallback_level <- if ("Unknown" %in% train_levels) "Unknown" else train_levels[1]
  n_recoded <- sum(!(unique(test_d$Classroom) %in% train_levels))
  test_d$Classroom <- ifelse(test_d$Classroom %in% train_levels, test_d$Classroom, fallback_level)
  test_d$Classroom <- factor(test_d$Classroom, levels = train_levels)

  n_dropped_mismatch <- 0
  n_dropped_nan <- 0
  nan_dump_done <- FALSE
  results <- lapply(split(test_d, test_d$StudentId), function(di) {
    if (nrow(di) == 0 || anyNA(di$Classroom)) return(NULL)
    X_i <- tryCatch(model.matrix(form_fixed, data = di), error = function(e) NULL)
    if (is.null(X_i) || nrow(X_i) != nrow(di)) return(NULL)
    ## Align X_i's columns to beta_hat by NAME, not position/count. When a training fold's
    ## Classroom factor is rank-deficient (the "fixed-effect model matrix is rank deficient so
    ## dropping 1 column / coefficient" warnings seen during this run -- typically a classroom
    ## sub-level with very few students, e.g. "Alg. Concepts 1A" with N=1), lme4 drops that
    ## column from beta_hat entirely, but model.matrix() on held-out data has no way to know
    ## that and still builds the full column set. The previous code assumed X_i and beta_hat
    ## always lined up 1:1 and did X_i %*% beta_hat directly -- which crashed the whole script
    ## ("Error in X_i %*% beta_hat : non-conformable arguments") the first time a held-out
    ## student actually landed in a rank-deficient fold (Design 7, Geometry held out). Matching
    ## by name and treating any beta_hat coefficient absent from X_i (or vice versa) as
    ## contributing 0 is the correct fallback: that's exactly what "no estimate available for
    ## this fixed-effect column" means for a student who was never going to get a level-specific
    ## coefficient anyway.
    common_cols <- intersect(colnames(X_i), names(beta_hat))
    if (length(common_cols) == 0) { n_dropped_mismatch <<- n_dropped_mismatch + 1; return(NULL) }
    r_i <- di$y - as.numeric(X_i[, common_cols, drop = FALSE] %*% beta_hat[common_cols])
    Z_i <- cbind(1, di$delta_days)
    V_i <- Z_i %*% D_hat %*% t(Z_i) + sigma2_hat * diag(nrow(Z_i))
    b_i <- tryCatch(D_hat %*% t(Z_i) %*% solve(V_i, r_i), error = function(e) NULL)
    ## The previous version only checked is.null(b_i) -- but solve() can succeed and still hand
    ## back NaN/Inf (e.g. when V_i is technically invertible but numerically degenerate for a
    ## student with very few observations), and is.null(NaN) is FALSE, so those students were
    ## being counted as "successfully scored" here even though their z-scored Slope value would
    ## later evaluate to NA anyway (is.na(NaN) is TRUE) and silently vanish at the
    ## FitAndScoreModels complete-cases filter -- which is exactly the "Slope_<construct>_z=N (all
    ## test dropped)" pattern seen for whichever construct/fold combination this run's diagnostics
    ## flagged, without this function's own "held-out students scored" diagnostic ever firing to
    ## explain it. Catching NaN/Inf here, counting it, and dumping the inputs on the first
    ## occurrence should show directly what's degenerate about these students' data.
    if (is.null(b_i) || anyNA(b_i) || any(!is.finite(b_i))) {
      if (!is.null(b_i) && !nan_dump_done) {
        nan_dump_done <<- TRUE
        cat(sprintf(
          "    [ScoreHeldOutStudents NaN dump] %s, student=%s: n_obs=%d, delta_days=%s, y=%s, sigma2_hat=%.6g, D_hat=[%.6g,%.6g;%.6g,%.6g], r_i=%s, V_i=%s, b_i=%s\n",
          construct_col, di$StudentId[1], nrow(di), paste(di$delta_days, collapse = ","),
          paste(round(di$y, 3), collapse = ","), sigma2_hat,
          D_hat[1,1], D_hat[1,2], D_hat[2,1], D_hat[2,2],
          paste(round(r_i, 4), collapse = ","), paste(round(as.numeric(V_i), 6), collapse = ","),
          paste(round(as.numeric(b_i), 6), collapse = ",")
        ))
      }
      n_dropped_nan <<- n_dropped_nan + 1
      return(NULL)
    }
    data.frame(StudentId = di$StudentId[1], RandomIntercept = b_i[1], RandomSlope = b_i[2])
  })
  out <- bind_rows(results)
  n_test_total <- n_distinct(test_d$StudentId)
  n_scored <- if (is.null(out)) 0 else n_distinct(out$StudentId)
  if (n_test_total > 0 && n_scored < n_test_total) {
    cat(sprintf(
      "    [ScoreHeldOutStudents] %s: only %d of %d held-out students scored (train_levels=%s; %d classroom values recoded to '%s'; %d dropped for zero column overlap; %d dropped for NaN/Inf estimate)\n",
      construct_col, n_scored, n_test_total, paste(train_levels, collapse = "/"),
      n_recoded, fallback_level, n_dropped_mismatch, n_dropped_nan
    ))
  }
  out
}

## Fits the growth model on train_ids for all 4 constructs and returns a data.frame with
## Baseline_<c>_z / Slope_<c>_z for BOTH train_ids and test_ids, standardized on train_ids only.
ScoreFold <- function(train_ids, test_ids, sample_df) {
  out <- sample_df %>%
    filter(StudentId %in% c(train_ids, test_ids)) %>%
    select(StudentId, FinalMath, all_of(paste0("Baseline_", names(constructs))))

  for (cl in names(constructs)) {
    construct_col <- constructs[[cl]]
    fit <- FitGrowthModelOnTraining(train_ids, construct_col)
    train_scores <- ScoreTrainingStudents(fit)
    test_scores  <- ScoreHeldOutStudents(fit, test_ids, construct_col)
    all_scores <- bind_rows(train_scores, test_scores)
    if (is.null(all_scores) || nrow(all_scores) == 0) {
      out[[paste0("Slope_", cl)]] <- NA_real_
      next
    }
    all_scores <- all_scores %>% transmute(StudentId, !!paste0("Slope_", cl) := RandomSlope)
    out <- out %>% left_join(all_scores, by = "StudentId")
  }

  train_mask <- out$StudentId %in% train_ids
  for (cl in names(constructs)) {
    bcol <- paste0("Baseline_", cl); scol <- paste0("Slope_", cl)
    b_mean <- mean(out[[bcol]][train_mask], na.rm = TRUE); b_sd <- sd(out[[bcol]][train_mask], na.rm = TRUE)
    s_mean <- mean(out[[scol]][train_mask], na.rm = TRUE); s_sd <- sd(out[[scol]][train_mask], na.rm = TRUE)
    ## THE actual root cause of every "N=0" / "fold dropped" symptom chased across the last several
    ## runs: when a training fold's growth model for a construct converges to (near-)zero
    ## between-student variance in the random slope (a real, legitimate singular/boundary fit --
    ## confirmed directly: VarCorr showed "StudentId.1 delta_days Std.Dev. 0.0000" for the
    ## Geometry-held-out/PAV fold, and every training AND held-out student's RandomSlope BLUP was
    ## exactly 0 as a result), the raw Slope_<c> column is constant (all zeros) among training
    ## students, so s_sd computes to exactly 0. (x - mean) / 0 is NaN for EVERY student in the
    ## fold -- training rows included, not just held-out ones, which is why FitAndScoreModels' own
    ## diagnostic kept showing train_cc=0 right alongside test_cc=0. That NaN then poisons the
    ## if_all() complete-cases filter for the WHOLE fold, discarding perfectly good data from the
    ## other three constructs. This is not a data problem or a coding error in the EB predictor
    ## (confirmed by hand-tracing one student's computation end to end, and by calling
    ## ScoreHeldOutStudents() directly on all 52 Geometry students, both of which produced correct,
    ## finite results) -- it's an unguarded division that should never have been allowed to
    ## propagate this far. When there is no between-student variance to standardize against, "no
    ## signal" is the correct z-score for every student (baseline and slope alike, guarded
    ## symmetrically since a degenerate baseline distribution is equally possible in principle),
    ## not NaN.
    b_z <- if (is.na(b_sd) || b_sd < 1e-8) rep(0, length(out[[bcol]])) else (out[[bcol]] - b_mean) / b_sd
    s_z <- if (is.na(s_sd) || s_sd < 1e-8) rep(0, length(out[[scol]])) else (out[[scol]] - s_mean) / s_sd
    out[[paste0(bcol, "_z")]] <- ifelse(is.na(out[[bcol]]), NA_real_, b_z)
    out[[paste0(scol, "_z")]] <- ifelse(is.na(out[[scol]]), NA_real_, s_z)
  }
  out %>% mutate(is_train = StudentId %in% train_ids)
}

## Fits Model A / Model B on the training rows of a scored fold and returns RAW sums of
## squares (not per-fold R^2) so callers can pool correctly across folds/repeats.
FitAndScoreModels <- function(scored_fold) {
  baseline_z_cols <- paste0("Baseline_", names(constructs), "_z")
  slope_z_cols    <- paste0("Slope_", names(constructs), "_z")
  needed_cols <- c("FinalMath", baseline_z_cols, slope_z_cols)

  train_raw <- scored_fold %>% filter(is_train)
  test_raw  <- scored_fold %>% filter(!is_train)
  train_cc <- train_raw %>% filter(if_all(all_of(needed_cols), ~ !is.na(.)))
  test_cc  <- test_raw  %>% filter(if_all(all_of(needed_cols), ~ !is.na(.)))
  if (nrow(train_cc) < 10 || nrow(test_cc) == 0) {
    ## Diagnostic: pinpoint WHICH column(s) are NA-ing out the fold, rather than just returning
    ## NULL and letting the whole fold silently collapse to N=0 downstream. Per-column NA counts
    ## on the (usually smaller, more informative) test side.
    na_counts <- sapply(needed_cols, function(col) sum(is.na(test_raw[[col]])))
    cat(sprintf(
      "    [FitAndScoreModels] fold dropped: train_raw=%d, train_cc=%d, test_raw=%d, test_cc=%d. Test-side NA counts: %s\n",
      nrow(train_raw), nrow(train_cc), nrow(test_raw), nrow(test_cc),
      paste(sprintf("%s=%d", names(na_counts), na_counts), collapse = ", ")
    ))
    return(NULL)
  }

  fA <- as.formula(paste("FinalMath ~", paste(baseline_z_cols, collapse = " + ")))
  fB <- as.formula(paste("FinalMath ~", paste(c(baseline_z_cols, slope_z_cols), collapse = " + ")))
  mA <- lm(fA, data = train_cc)
  mB <- lm(fB, data = train_cc)

  predA <- predict(mA, newdata = test_cc)
  predB <- predict(mB, newdata = test_cc)
  train_mean_grade <- mean(train_cc$FinalMath)

  list(
    n_test    = nrow(test_cc),
    ss_tot    = sum((test_cc$FinalMath - train_mean_grade)^2),
    ss_res_A  = sum((test_cc$FinalMath - predA)^2),
    ss_res_B  = sum((test_cc$FinalMath - predB)^2)
  )
}

PoolFoldResults <- function(fold_results_list) {
  fold_results_list <- Filter(Negate(is.null), fold_results_list)
  if (length(fold_results_list) == 0) return(data.frame(N = 0, r2_A = NA, r2_B = NA))
  ss_tot   <- sum(sapply(fold_results_list, function(x) x$ss_tot))
  ss_res_A <- sum(sapply(fold_results_list, function(x) x$ss_res_A))
  ss_res_B <- sum(sapply(fold_results_list, function(x) x$ss_res_B))
  n_total  <- sum(sapply(fold_results_list, function(x) x$n_test))
  data.frame(N = n_total, r2_A = 1 - ss_res_A / ss_tot, r2_B = 1 - ss_res_B / ss_tot)
}

MakeRandomFolds <- function(ids, k) {
  ids <- sample(ids)  # shuffle
  split(ids, cut(seq_along(ids), breaks = k, labels = FALSE))
}

MakeStratifiedFolds <- function(df, strata_col, k) {
  # returns a list of k vectors of StudentId, proportionally representing each stratum.
  # Guards against strata smaller than k (this was first triggered under an earlier,
  # since-corrected min_obs_per_student=5 config, where Math8 had only N=4 -- kept general
  # here since any small course family could hit the same edge case): cut() errors on
  # breaks=0 for an empty stratum, and a
  # stratum with 1 < length(ids) < k needs a cycle-assignment instead of cut()'s equal-width
  # binning, which can otherwise produce fewer than length(ids) non-empty bins).
  fold_lists <- vector("list", k)
  for (i in seq_len(k)) fold_lists[[i]] <- character(0)
  for (s in unique(df[[strata_col]])) {
    ids <- sample(df$StudentId[df[[strata_col]] == s])
    if (length(ids) == 0) next
    if (length(ids) < k) {
      assign_fold <- rep_len(seq_len(k), length(ids))
      for (i in seq_along(ids)) fold_lists[[assign_fold[i]]] <- c(fold_lists[[assign_fold[i]]], ids[i])
      next
    }
    parts <- split(ids, cut(seq_along(ids), breaks = k, labels = FALSE))
    for (i in seq_along(parts)) fold_lists[[i]] <- c(fold_lists[[i]], parts[[i]])
  }
  fold_lists
}

BuildTertiles <- function(labeled_df) {
  # Stratification input only (never used for scoring/fitting) -- mean of the 4 constructs'
  # FULL-SAMPLE RandomSlope_z, read from the existing growth_mixture_hierarchical_sumscore_
  # blups_*.csv files if present. See header comment's ASSUMPTIONS section.
  #
  # Tertiles are computed WITHIN each course family (via group_by(CourseFamily) below), not
  # globally -- a global ntile() over the whole course-labeled sample can leave a small family
  # (e.g. Math8, N=4) with zero members in one of the three tertile bins, which is exactly what
  # produced the "invalid number of intervals" crash in MakeStratifiedFolds the first time this
  # ran. labeled_df must have StudentId and CourseFamily columns.
  ids <- labeled_df$StudentId
  slope_mats <- list()
  for (cl in names(constructs)) {
    p <- sprintf(existing_blup_csv_template, cl)
    if (file.exists(p)) {
      b <- read.csv(p, colClasses = c(StudentId = "character"))
      slope_mats[[cl]] <- b %>% transmute(StudentId, !!paste0("z_", cl) := RandomSlope_z)
    }
  }
  if (length(slope_mats) == 0) {
    cat("  BuildTertiles(): no existing growth_mixture_hierarchical_sumscore_blups_*.csv files\n")
    cat("  found for stratification input -- tertile design will fall back to a random tertile\n")
    cat("  assignment (equivalent to plain stratified-by-course K-fold plus a no-op tertile).\n")
    return(labeled_df %>%
             group_by(CourseFamily) %>%
             mutate(tertile = sample(rep_len(1:min(3, n()), n()))) %>%
             ungroup() %>%
             select(StudentId, tertile))
  }
  combined <- Reduce(function(a, b) full_join(a, b, by = "StudentId"), slope_mats)
  combined$mean_z <- rowMeans(combined %>% select(starts_with("z_")), na.rm = TRUE)
  combined <- combined %>%
    filter(StudentId %in% ids) %>%
    inner_join(labeled_df %>% select(StudentId, CourseFamily), by = "StudentId") %>%
    group_by(CourseFamily) %>%
    mutate(tertile = ntile(mean_z, min(3, n()))) %>%
    ungroup()
  combined %>% select(StudentId, tertile)
}


## ---------------------------------------------------------------------
## Design 1: Leave-one-student-out, full jointly-modeled sample
## ---------------------------------------------------------------------

cat(sprintf("\n[Design 1/7] Leave-one-student-out, full sample (N=%d) -- this refits 4 growth\n", nrow(joint_df)))
cat("models per held-out student, so this is the slowest design. Progress printed every 20 students.\n")

all_ids <- joint_df$StudentId
loso_folds <- list()
for (i in seq_along(all_ids)) {
  if (i %% 20 == 0) cat(sprintf("  ... %d / %d\n", i, length(all_ids)))
  train_ids <- setdiff(all_ids, all_ids[i])
  test_ids  <- all_ids[i]
  scored <- ScoreFold(train_ids, test_ids, joint_df)
  loso_folds[[i]] <- FitAndScoreModels(scored)
}
result_loso <- PoolFoldResults(loso_folds)
cat(sprintf("Design 1 (leave-one-student-out, full sample): N=%d, R2_A=%.4f, R2_B=%.4f\n",
            result_loso$N, result_loso$r2_A, result_loso$r2_B))


## ---------------------------------------------------------------------
## Design 2: Random K-fold, full jointly-modeled sample
## ---------------------------------------------------------------------

cat(sprintf("\n[Design 2/7] Random %d-fold, full sample, averaged over %d repeats\n", K_FOLDS, N_REPEATS))
repeat_results <- list()
for (r in seq_len(N_REPEATS)) {
  folds <- MakeRandomFolds(all_ids, K_FOLDS)
  fold_results <- lapply(folds, function(test_ids) {
    train_ids <- setdiff(all_ids, test_ids)
    FitAndScoreModels(ScoreFold(train_ids, test_ids, joint_df))
  })
  repeat_results[[r]] <- PoolFoldResults(fold_results)
  cat(sprintf("  repeat %d/%d: R2_A=%.4f, R2_B=%.4f\n", r, N_REPEATS, repeat_results[[r]]$r2_A, repeat_results[[r]]$r2_B))
}
result_randomkfold <- data.frame(
  N = mean(sapply(repeat_results, function(x) x$N)),
  r2_A = mean(sapply(repeat_results, function(x) x$r2_A), na.rm = TRUE),
  r2_B = mean(sapply(repeat_results, function(x) x$r2_B), na.rm = TRUE)
)
cat(sprintf("Design 2 (random %d-fold, full sample, mean over %d repeats): R2_A=%.4f, R2_B=%.4f\n",
            K_FOLDS, N_REPEATS, result_randomkfold$r2_A, result_randomkfold$r2_B))


## ---------------------------------------------------------------------
## Design 3: K-fold stratified by course family, course-labeled subsample
## ---------------------------------------------------------------------

cat(sprintf("\n[Design 3/7] %d-fold stratified by course family, N=%d, averaged over %d repeats\n",
            K_FOLDS, nrow(course_labeled_df), N_REPEATS))
repeat_results <- list()
for (r in seq_len(N_REPEATS)) {
  folds <- MakeStratifiedFolds(course_labeled_df, "CourseFamily", K_FOLDS)
  fold_results <- lapply(folds, function(test_ids) {
    train_ids <- setdiff(course_labeled_df$StudentId, test_ids)
    FitAndScoreModels(ScoreFold(train_ids, test_ids, course_labeled_df))
  })
  repeat_results[[r]] <- PoolFoldResults(fold_results)
}
result_coursekfold <- data.frame(
  N = mean(sapply(repeat_results, function(x) x$N)),
  r2_A = mean(sapply(repeat_results, function(x) x$r2_A), na.rm = TRUE),
  r2_B = mean(sapply(repeat_results, function(x) x$r2_B), na.rm = TRUE)
)
cat(sprintf("Design 3 (K-fold stratified by course, mean over %d repeats): R2_A=%.4f, R2_B=%.4f\n",
            N_REPEATS, result_coursekfold$r2_A, result_coursekfold$r2_B))


## ---------------------------------------------------------------------
## Design 4: K-fold stratified by course family x trajectory tertile
## ---------------------------------------------------------------------

cat(sprintf("\n[Design 4/7] %d-fold stratified by course family x trajectory tertile, averaged over %d repeats\n",
            K_FOLDS, N_REPEATS))
tertiles <- BuildTertiles(course_labeled_df)
course_tertile_df <- course_labeled_df %>%
  left_join(tertiles, by = "StudentId") %>%
  mutate(strata = paste(CourseFamily, tertile, sep = "_"))

repeat_results <- list()
for (r in seq_len(N_REPEATS)) {
  folds <- MakeStratifiedFolds(course_tertile_df, "strata", K_FOLDS)
  fold_results <- lapply(folds, function(test_ids) {
    train_ids <- setdiff(course_tertile_df$StudentId, test_ids)
    FitAndScoreModels(ScoreFold(train_ids, test_ids, course_tertile_df))
  })
  repeat_results[[r]] <- PoolFoldResults(fold_results)
}
result_tertilekfold <- data.frame(
  N = mean(sapply(repeat_results, function(x) x$N)),
  r2_A = mean(sapply(repeat_results, function(x) x$r2_A), na.rm = TRUE),
  r2_B = mean(sapply(repeat_results, function(x) x$r2_B), na.rm = TRUE)
)
cat(sprintf("Design 4 (K-fold x tertile, mean over %d repeats): R2_A=%.4f, R2_B=%.4f\n",
            N_REPEATS, result_tertilekfold$r2_A, result_tertilekfold$r2_B))


## ---------------------------------------------------------------------
## Design 5: Leave-one-course-out (3 folds: Algebra / Geometry / Math8 held out)
## ---------------------------------------------------------------------

cat("\n[Design 5/7] Leave-one-course-out\n")
loco_rows <- list()
for (fam in c("Algebra", "Geometry", "Math8")) {
  test_ids  <- course_labeled_df$StudentId[course_labeled_df$CourseFamily == fam]
  train_ids <- setdiff(course_labeled_df$StudentId, test_ids)
  r <- FitAndScoreModels(ScoreFold(train_ids, test_ids, course_labeled_df))
  pooled <- PoolFoldResults(list(r))
  cat(sprintf("  %s: N=%d, R2_A=%.4f, R2_B=%.4f\n", fam, pooled$N, pooled$r2_A, pooled$r2_B))
  loco_rows[[fam]] <- pooled
}


## ---------------------------------------------------------------------
## Design 6: Seeded leave-one-course-out
## ---------------------------------------------------------------------

cat("\n[Design 6/7] Seeded leave-one-course-out\n")
seeded_rows <- list()
for (fam in c("Algebra", "Geometry", "Math8")) {
  held_ids  <- course_labeled_df$StudentId[course_labeled_df$CourseFamily == fam]
  other_ids <- setdiff(course_labeled_df$StudentId, held_ids)
  for (seed_frac in SEED_FRACTIONS) {
    repeat_results <- list()
    for (r in seq_len(N_REPEATS)) {
      n_seed <- round(seed_frac * length(held_ids))
      seeded_ids <- if (n_seed > 0) sample(held_ids, n_seed) else character(0)
      test_ids  <- setdiff(held_ids, seeded_ids)
      train_ids <- union(other_ids, seeded_ids)
      if (length(test_ids) == 0) next
      repeat_results[[r]] <- FitAndScoreModels(ScoreFold(train_ids, test_ids, course_labeled_df))
    }
    pooled <- PoolFoldResults(repeat_results)
    cat(sprintf("  %s, seed=%.0f%%: N=%d, R2_A=%.4f, R2_B=%.4f\n",
                fam, seed_frac * 100, pooled$N, pooled$r2_A, pooled$r2_B))
    seeded_rows[[paste(fam, seed_frac)]] <- data.frame(family = fam, seed_fraction = seed_frac, pooled)
  }
}


## ---------------------------------------------------------------------
## Design 7: Learning-curve (vary out-of-domain training size, held-out course fixed at 0% seed)
## ---------------------------------------------------------------------

cat("\n[Design 7/7] Learning curve (out-of-domain training-set size sweep)\n")
learning_rows <- list()
for (fam in c("Algebra", "Geometry", "Math8")) {
  held_ids  <- course_labeled_df$StudentId[course_labeled_df$CourseFamily == fam]
  other_ids <- setdiff(course_labeled_df$StudentId, held_ids)
  for (frac in LEARNING_CURVE_FRACTIONS) {
    repeat_results <- list()
    for (r in seq_len(N_REPEATS)) {
      n_train <- max(10, round(frac * length(other_ids)))
      train_ids <- sample(other_ids, min(n_train, length(other_ids)))
      repeat_results[[r]] <- FitAndScoreModels(ScoreFold(train_ids, held_ids, course_labeled_df))
    }
    pooled <- PoolFoldResults(repeat_results)
    cat(sprintf("  %s, training_fraction=%.0f%%: N=%d, R2_A=%.4f, R2_B=%.4f\n",
                fam, frac * 100, pooled$N, pooled$r2_A, pooled$r2_B))
    learning_rows[[paste(fam, frac)]] <- data.frame(family = fam, training_fraction = frac, pooled)
  }
}


## ---------------------------------------------------------------------
## Write combined results
## ---------------------------------------------------------------------

summary_df <- bind_rows(
  data.frame(design = "leave_one_student_out", family = NA, seed_fraction = NA, training_fraction = NA, result_loso),
  data.frame(design = "random_kfold", family = NA, seed_fraction = NA, training_fraction = NA, result_randomkfold),
  data.frame(design = "kfold_stratified_by_course", family = NA, seed_fraction = NA, training_fraction = NA, result_coursekfold),
  data.frame(design = "kfold_stratified_by_course_x_tertile", family = NA, seed_fraction = NA, training_fraction = NA, result_tertilekfold),
  bind_rows(lapply(names(loco_rows), function(fam) data.frame(design = "leave_one_course_out", family = fam, seed_fraction = NA, training_fraction = NA, loco_rows[[fam]]))),
  bind_rows(lapply(seeded_rows, function(x) data.frame(design = "seeded_leave_one_course_out", x))),
  bind_rows(lapply(learning_rows, function(x) data.frame(design = "learning_curve", x)))
)

write.csv(summary_df, out_csv, row.names = FALSE)
cat(sprintf("\nWrote %s\n", out_csv))
cat("\nDone. Compare result_loso / result_coursekfold / loco_rows directly against Table\n")
cat("\\ref{tab:oos_summary} in lak_2026.tex (N=228 / 135 / 66-52-17, respectively) before\n")
cat("updating any text in the manuscript.\n")
