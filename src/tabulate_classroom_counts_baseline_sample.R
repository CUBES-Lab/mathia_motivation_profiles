  ## tabulate_classroom_counts_baseline_sample.R
##
## Reports how many of the 311-student baseline-and-trajectory sample fall into each individual
## classroom level, rather than the 3-family grouping (Algebra family / Geometry / Math 8) used
## downstream by the course-stratified cross-validation designs. No existing script or table in
## this project reports this breakdown, only the merged-family one (Table tab:oos_summary).
##
## Eligibility, input file, and the Classroom "Unknown" fill are copied verbatim from
## fit_sumscore_growth_curve_blups.R / rq_out_of_sample_course_generalization_cv.R so this
## reproduces the exact same pooled-eligible sample those scripts call N=311.

library(dplyr)

raw_trajectories_csv <- "data/processed/sumscore_survey_trajectories_by_day.csv"

delta_day_threshold_min <- 5
delta_day_threshold_max <- 50
min_obs_per_student     <- 3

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

cat(sprintf("Pooled-eligible baseline + trajectory sample: N=%d (should match the paper's 311)\n\n",
            length(eligible_students)))

## One row per student, first non-missing Classroom value (a student's classroom is constant
## across their rows in this file, so first() is equivalent to a distinct-and-check here).
classroom_per_student <- raw_df %>%
  filter(StudentId %in% eligible_students) %>%
  group_by(StudentId) %>%
  summarise(Classroom = first(Classroom), .groups = "drop")

cat("Individual classroom levels (5 named classes + Unknown, matches the growth-curve model's\n")
cat("own Classroom fixed effect):\n")
print(table(classroom_per_student$Classroom))

cat("\nSame counts, grouped into the 3 course families used by the course-stratified CV designs\n")
cat("(Algebra family = Pre. Algebra 7 + Alg I + Alg. Concepts 1A):\n")
CourseFamily <- function(classroom) {
  case_when(
    classroom %in% c("Pre. Algebra 7", "Alg I", "Alg. Concepts 1A") ~ "Algebra family",
    classroom == "Geometry" ~ "Geometry",
    classroom == "Math 8"   ~ "Math8",
    TRUE ~ "Unknown"
  )
}
print(table(CourseFamily(classroom_per_student$Classroom)))
