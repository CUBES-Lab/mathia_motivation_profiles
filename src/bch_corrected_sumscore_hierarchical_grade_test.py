"""bch_corrected_sumscore_hierarchical_grade_test.py

Sibling to bch_corrected_survey_cluster_outcome_tests.py, applied to the raw-sum-score day-indexed
hierarchical clustering (fit_sumscore_growth_params_hierarchical_clusters.R) instead of the CFA-
latent survey-level clustering. Same rationale: the naive Mann-Whitney/Welch/Kruskal-Wallis test on
hard cluster labels ignores classification uncertainty in the K=2 assignment itself, which the
BCH (bias-adjusted three-step) correction accounts for by fitting an independent probabilistic
(StepMix Gaussian mixture) measurement model on the SAME (RandomIntercept_z, RandomSlope_z) feature
space the Ward's-linkage clustering was built on, then using that model's posterior responsibilities
-- corrected via compute_bch_matrix -- for a bias-adjusted estimate of each class's mean FinalMath.

Only the Grade test is run here (no BehavioralConvergence test -- that comparison in the original
script is specific to the survey-level/position-indexed line of inquiry and doesn't have a day-
indexed equivalent built yet).

All machinery (FitMeasurementModel, CorrectedRespMatrix, BuildInitializedStructuralModel,
StructuralClassEstimate, PermutationTestBCH) is copied unchanged from the already-tested original
script -- only the input file templates and the dropped BehavioralConvergence test differ.
"""
import numpy as np
import pandas as pd
from stepmix import StepMix
from stepmix.corrections import compute_bch_matrix
from stepmix import utils as stepmix_utils
from sklearn.metrics import adjusted_rand_score
from statsmodels.stats.multitest import multipletests

CONSTRUCTS = ["SelfEff", "MAP", "PAP", "PAV"]
BLUP_CSV_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_blups_%s.csv"
HIERARCHICAL_ASSIGNMENTS_TEMPLATE = "data/processed/growth_mixture_hierarchical_sumscore_class_assignments_%s_k_2.csv"
FEATURE_COLS = ["RandomIntercept_z", "RandomSlope_z"]

N_COMPONENTS = 2
N_PERMUTATIONS = 5000
RANDOM_SEED = 42
MIN_N_FOR_TEST = 20

OUT_CSV = "results/bch_corrected_sumscore_hierarchical_grade_test_results.csv"


def FitMeasurementModel(features, random_state=RANDOM_SEED):
    model = StepMix(
        n_components=N_COMPONENTS,
        measurement="continuous",
        structural="gaussian_unit",
        n_steps=1,
        random_state=random_state,
        verbose=0,
        progress_bar=0,
    )
    model.em(features)
    soft_resp = model.predict_proba_class(features)
    return model, soft_resp


def CorrectedRespMatrix(soft_resp, assignment="modal"):
    _, d_inv = compute_bch_matrix(soft_resp, assignment)
    resp = stepmix_utils.modal(soft_resp, clip=True) if assignment == "modal" else soft_resp
    resp_corrected = resp @ d_inv
    return resp_corrected, resp


def BuildInitializedStructuralModel(n_rows, structural_type):
    sm = StepMix(
        n_components=N_COMPONENTS,
        measurement="continuous",
        structural=structural_type,
        n_steps=1,
        random_state=RANDOM_SEED,
        verbose=0,
        progress_bar=0,
    )
    dummy_x = np.zeros((n_rows, len(FEATURE_COLS)))
    sm.em(dummy_x, sample_weight=None)
    return sm


def StructuralClassEstimate(sm, resp_slice, y_slice, y_col_name="y"):
    sm.m_step_structural(resp_slice, y_slice.reshape(-1, 1))
    sm_df = sm.get_sm_df(y_names=[y_col_name])
    class0_val = sm_df.iloc[0][0]
    class1_val = sm_df.iloc[0][1]
    return class1_val - class0_val


def PermutationTestBCH(resp_corrected, resp_naive, y, structural_type,
                        n_permutations=N_PERMUTATIONS, rng=None):
    if rng is None:
        rng = np.random.default_rng(RANDOM_SEED)

    y = np.asarray(y, dtype=float)
    sm = BuildInitializedStructuralModel(len(y), structural_type)

    observed_corrected = StructuralClassEstimate(sm, resp_corrected, y)
    observed_naive = StructuralClassEstimate(sm, resp_naive, y)

    n_at_least_as_extreme = 0
    for _ in range(n_permutations):
        y_perm = rng.permutation(y)
        perm_stat = StructuralClassEstimate(sm, resp_corrected, y_perm)
        if abs(perm_stat) >= abs(observed_corrected):
            n_at_least_as_extreme += 1

    p_value = (1 + n_at_least_as_extreme) / (n_permutations + 1)
    return observed_corrected, observed_naive, p_value


def RunOneConstruct(construct, rng, n_permutations=N_PERMUTATIONS):
    blup_csv = BLUP_CSV_TEMPLATE % construct
    blup_df = pd.read_csv(blup_csv, dtype={"StudentId": str})
    missing_feature_cols = [c for c in FEATURE_COLS if c not in blup_df.columns]
    if missing_feature_cols:
        print(f"{construct}: missing feature column(s) {missing_feature_cols} -- skipping.")
        return []
    blup_df = blup_df.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    features = blup_df[FEATURE_COLS].to_numpy(dtype=float)
    model, soft_resp = FitMeasurementModel(features, random_state=RANDOM_SEED)
    resp_corrected_full, resp_naive_full = CorrectedRespMatrix(soft_resp, assignment="modal")
    modal_classes = stepmix_utils.modal(soft_resp, clip=True).argmax(axis=1)

    ari_vs_hierarchical = np.nan
    hier_csv = HIERARCHICAL_ASSIGNMENTS_TEMPLATE % construct
    try:
        hier_df = pd.read_csv(hier_csv, dtype={"StudentId": str}).rename(columns={"Class": "HierClass"})
        merged_hier = blup_df[["StudentId"]].assign(ModalClass=modal_classes).merge(
            hier_df, on="StudentId", how="inner")
        if len(merged_hier) >= MIN_N_FOR_TEST:
            ari_vs_hierarchical = adjusted_rand_score(merged_hier["ModalClass"], merged_hier["HierClass"])
    except FileNotFoundError:
        print(f"{construct}: {hier_csv} not found -- skipping hierarchical-agreement diagnostic.")

    rows = []
    if "FinalMath" in blup_df.columns:
        has_grade = blup_df["FinalMath"].notna().to_numpy()
        n_grade = int(has_grade.sum())
        if n_grade >= MIN_N_FOR_TEST:
            resp_corr_g = resp_corrected_full[has_grade]
            resp_naive_g = resp_naive_full[has_grade]
            y_grade = blup_df.loc[has_grade, "FinalMath"].to_numpy(dtype=float)
            obs_corr, obs_naive, p_raw = PermutationTestBCH(
                resp_corr_g, resp_naive_g, y_grade, structural_type="gaussian_unit", rng=rng,
                n_permutations=n_permutations)
            print(f"\n#### {construct} vs. Grade (n={n_grade}) ####")
            print(f"  ARI vs. hierarchical K=2 = {ari_vs_hierarchical:.4f}")
            print(f"  BCH-corrected class1-class0 diff = {obs_corr:.4f}   "
                  f"naive (uncorrected) diff = {obs_naive:.4f}   permutation p = {p_raw:.4f}")
            rows.append({
                "Construct": construct, "Outcome": "Grade", "N": n_grade,
                "ARI_vs_Hierarchical": ari_vs_hierarchical,
                "ObservedDiffCorrected": obs_corr, "ObservedDiffNaive": obs_naive,
                "PValueRaw": p_raw,
            })
        else:
            print(f"{construct} vs. Grade: only {n_grade} students with FinalMath (< {MIN_N_FOR_TEST}) -- skipping.")
    else:
        print(f"{construct}: no FinalMath column in {blup_csv} -- skipping Grade test.")

    return rows


def main(n_permutations=N_PERMUTATIONS):
    rng = np.random.default_rng(RANDOM_SEED)
    all_rows = []
    for construct in CONSTRUCTS:
        all_rows.extend(RunOneConstruct(construct, rng, n_permutations=n_permutations))

    if not all_rows:
        raise SystemExit("No construct had enough data -- nothing to report.")

    results_df = pd.DataFrame(all_rows)
    _, holm_p, _, _ = multipletests(results_df["PValueRaw"], method="holm")
    _, bh_p, _, _ = multipletests(results_df["PValueRaw"], method="fdr_bh")
    results_df["PValueHolm"] = holm_p
    results_df["PValueBH"] = bh_p
    results_df = results_df.sort_values("PValueHolm").reset_index(drop=True)

    results_df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {OUT_CSV} ({len(results_df)} construct(s) tested).")

    survivors = results_df[results_df["PValueHolm"] < 0.05]
    print("\n#### Constructs surviving Holm correction at p < 0.05 (if any) ####")
    if len(survivors) == 0:
        print("None.")
    else:
        print(survivors.to_string())


if __name__ == "__main__":
    main()
