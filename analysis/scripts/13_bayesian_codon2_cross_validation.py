#!/usr/bin/env python3
"""Species-level CV for Eq. 5-consistent codon-2 compositional DM models."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS_ROOT / "src" / "tis_codon2"))

DEFAULT_CACHE_ROOT = Path.cwd() / "results"
DEFAULT_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_CACHE_ROOT / "mpl_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(DEFAULT_CACHE_ROOT / "xdg_cache"))
PYTENSOR_COMPILEDIR = DEFAULT_CACHE_ROOT / "pytensor_cache"
PYTENSOR_COMPILEDIR.mkdir(parents=True, exist_ok=True)
compiledir_flag = f"compiledir={PYTENSOR_COMPILEDIR}"
existing_pytensor_flags = os.environ.get("PYTENSOR_FLAGS")
if existing_pytensor_flags:
    if "compiledir=" not in existing_pytensor_flags:
        os.environ["PYTENSOR_FLAGS"] = f"{existing_pytensor_flags},{compiledir_flag}"
else:
    os.environ["PYTENSOR_FLAGS"] = compiledir_flag

import arviz as az
import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from codon_features import (
    AA_LEVELS,
    GROUP_ORDER,
    NT_LEVELS,
    SPECIES_GROUPS,
    XCG_CODONS,
    codon_feature_table,
    one_hot,
    parse_sequence_counts,
    posterior_array,
    read_probability_inputs,
    reconstruct_codon_counts,
    smooth_distribution,
)
from codon2_bayesian_model_core import MODEL_SPECS, fit_model, phase_product_baseline


DEFAULT_MODELS = ",".join(
    [
        "phase_null",
        "nucleotide_site",
        "amino_acid",
        "nucleotide_site_plus_amino_acid",
        "extended_xcg",
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run stratified species-level CV for Eq. 5 codon-2 models."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--species-metadata",
        type=Path,
        default=None,
        help="Processed CSV/TSV with species and TIS sequence counts.",
    )
    parser.add_argument("--sequence-counts-tex", type=Path, default=Path("elsarticle-main.tex"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/bayesian_codon2_cross_validation")
    )
    parser.add_argument(
        "--models",
        default=DEFAULT_MODELS,
    )
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--fold-list", default=None)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument("--max-treedepth", type=int, default=14)
    parser.add_argument("--random-seed", type=int, default=260530)
    parser.add_argument("--prior-scale", type=float, default=1.0)
    parser.add_argument("--group-scale", type=float, default=0.5)
    parser.add_argument("--progressbar", action="store_true")
    parser.add_argument("--save-idata", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def make_group_stratified_folds(
    species: list[str], groups: pd.Series, n_folds: int, seed: int
) -> pd.DataFrame:
    """Assign species to cross-validation folds while balancing taxonomic groups."""
    rng = np.random.default_rng(seed)
    rows = []
    fold_sizes = np.zeros(n_folds, dtype=int)
    group_fold_counts = {group: np.zeros(n_folds, dtype=int) for group in GROUP_ORDER}
    for group in GROUP_ORDER:
        members = [species_name for species_name in species if groups.loc[species_name] == group]
        if not members:
            continue
        members = list(rng.permutation(members))
        for species_name in members:
            fold_order = rng.permutation(n_folds)
            fold = min(
                fold_order,
                key=lambda candidate: (group_fold_counts[group][candidate], fold_sizes[candidate]),
            )
            rows.append({"species": species_name, "group": group, "fold": int(fold)})
            fold_sizes[fold] += 1
            group_fold_counts[group][fold] += 1
    out = pd.DataFrame(rows).sort_values(["fold", "group", "species"]).reset_index(drop=True)
    if sorted(out["species"]) != sorted(species):
        raise ValueError("Fold assignment does not contain every species exactly once")
    fold_counts = out.groupby("fold")["species"].size()
    if len(fold_counts) != n_folds or (fold_counts == 0).any():
        raise ValueError(f"At least one fold is empty: {fold_counts.to_dict()}")
    return out


def softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=axis, keepdims=True)


def dirichlet_multinomial_logpmf(counts: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Evaluate the Dirichlet-multinomial log probability for count vectors."""
    totals = counts.sum(axis=-1)
    alpha_sum = alpha.sum(axis=-1)
    return (
        gammaln(totals + 1)
        - gammaln(counts + 1).sum(axis=-1)
        + gammaln(alpha_sum)
        - gammaln(alpha_sum + totals)
        + (gammaln(alpha + counts) - gammaln(alpha)).sum(axis=-1)
    )


def score_heldout_species(
    idata: az.InferenceData,
    model_name: str,
    test_counts: pd.DataFrame,
    test_baseline: pd.DataFrame,
    test_groups: pd.Series,
    features: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
    """Score held-out species using posterior draws from a fitted training model."""
    spec = MODEL_SPECS[model_name]
    rng = np.random.default_rng(seed)
    codons = list(test_counts.columns)
    n_samples = idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
    n_species = len(test_counts)
    n_codons = len(codons)
    eta = np.zeros((n_samples, n_species, n_codons), dtype=float)
    group_index = test_groups.map({group: i for i, group in enumerate(GROUP_ORDER)}).to_numpy(int)

    if spec.include_nt:
        for var_name, feature_col in [("n4", "n4"), ("n5", "n5"), ("n6", "n6")]:
            group_total = posterior_array(idata, f"{var_name}_group_total")
            design = one_hot(features[feature_col], NT_LEVELS)
            eta += np.einsum("sbn,cn->sbc", group_total[:, group_index, :], design)
    if spec.include_aa:
        group_total = posterior_array(idata, "aa_group_total")
        design = one_hot(features["aa"], AA_LEVELS)
        eta += np.einsum("sba,ca->sbc", group_total[:, group_index, :], design)
    if spec.include_xcg:
        xcg = features["codon"].isin(XCG_CODONS).astype(float).to_numpy()
        eta += posterior_array(idata, "xcg_effect").reshape(-1, 1, 1) * xcg[None, None, :]

    baseline_probs = (
        smooth_distribution(test_baseline).loc[test_counts.index, codons].to_numpy(float)
    )
    pi = softmax(np.log(baseline_probs)[None, :, :] + eta, axis=2)
    log_kappa_mu = posterior_array(idata, "log_kappa_mu").reshape(-1)
    log_kappa_sigma = posterior_array(idata, "log_kappa_sigma").reshape(-1)
    new_species_raw = rng.normal(0.0, 1.0, size=(n_samples, n_species))
    kappa = np.exp(log_kappa_mu[:, None] + log_kappa_sigma[:, None] * new_species_raw)
    alpha = pi * kappa[:, :, None]
    counts = test_counts.to_numpy(int)
    rows = []
    for species_idx, species_name in enumerate(test_counts.index):
        sample_logp = dirichlet_multinomial_logpmf(
            counts[species_idx][None, :], alpha[:, species_idx, :]
        )
        rows.append(
            {
                "model": model_name,
                "species": species_name,
                "group": test_groups.loc[species_name],
                "elpd": float(logsumexp(sample_logp) - np.log(len(sample_logp))),
                "mean_logp": float(np.mean(sample_logp)),
                "sd_logp": float(np.std(sample_logp, ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def summarize_cv(species_scores: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize species-level expected log predictive densities by model."""
    rows = []
    for model, sub in species_scores.groupby("model", sort=False):
        values = sub["elpd"].to_numpy(float)
        rows.append(
            {
                "model": model,
                "elpd": float(values.sum()),
                "se": float(np.sqrt(len(values) * np.var(values, ddof=1))),
                "n_species": int(len(values)),
            }
        )
    summary = pd.DataFrame(rows).sort_values("elpd", ascending=False).reset_index(drop=True)
    diff_rows = []
    pivot = species_scores.pivot(index="species", columns="model", values="elpd")
    for model_a in pivot.columns:
        for model_b in pivot.columns:
            if model_a == model_b:
                continue
            diff = pivot[model_a] - pivot[model_b]
            diff_rows.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "elpd_diff_a_minus_b": float(diff.sum()),
                    "se": float(np.sqrt(len(diff) * np.var(diff.to_numpy(float), ddof=1))),
                }
            )
    return summary, pd.DataFrame(diff_rows)


def main() -> None:
    """Run group-stratified species-level cross-validation for codon-2 models."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fit_idata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(args)]).to_csv(
        args.output_dir / "codon2_comp_cv_run_config.csv", index=False
    )
    observed, _ = read_probability_inputs(args.data_dir)
    sequence_count_path = (
        args.species_metadata if args.species_metadata is not None else args.sequence_counts_tex
    )
    counts, validation = reconstruct_codon_counts(
        observed, parse_sequence_counts(sequence_count_path)
    )
    cds_codon_usage = pd.read_csv(args.data_dir / "O_codonCDS.csv", index_col=0)
    baseline, phase_background = phase_product_baseline(
        cds_codon_usage.loc[observed.index], list(observed.columns)
    )
    features = codon_feature_table(list(observed.columns))
    groups = pd.Series(
        {species: SPECIES_GROUPS[species] for species in observed.index}, name="group"
    )
    folds = make_group_stratified_folds(list(observed.index), groups, args.folds, args.random_seed)
    folds.to_csv(args.output_dir / "codon2_comp_cv_fold_assignment.csv", index=False)
    validation.to_csv(args.output_dir / "codon2_comp_cv_count_validation.csv")
    baseline.to_csv(args.output_dir / "codon2_comp_cv_phase_product_baseline.csv")
    phase_background.to_csv(args.output_dir / "codon2_comp_cv_phase_backgrounds.csv", index=False)
    fold_indices = (
        list(range(args.folds))
        if args.fold_list is None
        else [int(value.strip()) for value in args.fold_list.split(",") if value.strip()]
    )
    bad_folds = sorted(set(fold_indices).difference(range(args.folds)))
    if bad_folds:
        raise ValueError(f"Fold indices outside 0..{args.folds - 1}: {bad_folds}")
    selected = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = sorted(set(selected).difference(MODEL_SPECS))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")

    species_score_path = args.output_dir / "codon2_comp_cv_species_scores.csv"
    fold_score_path = args.output_dir / "codon2_comp_cv_fold_scores.csv"
    diagnostics_path = args.output_dir / "codon2_comp_cv_diagnostics.csv"
    existing_species = (
        pd.read_csv(species_score_path, keep_default_na=False)
        if species_score_path.exists() and not args.force
        else pd.DataFrame()
    )
    existing_keys = (
        set(zip(existing_species["model"], existing_species["species"]))
        if not existing_species.empty
        else set()
    )
    species_rows = (
        [] if args.force or existing_species.empty else existing_species.to_dict("records")
    )
    fold_rows = (
        []
        if args.force or not fold_score_path.exists()
        else pd.read_csv(fold_score_path, keep_default_na=False).to_dict("records")
    )
    diagnostic_rows = (
        []
        if args.force or not diagnostics_path.exists()
        else pd.read_csv(diagnostics_path, keep_default_na=False).to_dict("records")
    )
    for model_idx, model_name in enumerate(selected):
        for fold in fold_indices:
            test_species = folds.loc[folds["fold"] == fold, "species"].tolist()
            if all((model_name, species_name) in existing_keys for species_name in test_species):
                print(f"Skipping {model_name} fold {fold}: existing scores found", flush=True)
                continue
            train_species = [
                species_name for species_name in observed.index if species_name not in test_species
            ]
            n_train = len(train_species)
            n_test = len(test_species)
            print(
                f"Fitting {model_name} fold {fold}: train={n_train} test={n_test}",
                flush=True,
            )
            idata, _metrics, diagnostics, _species_fit = fit_model(
                MODEL_SPECS[model_name],
                counts.loc[train_species],
                baseline.loc[train_species],
                features,
                groups.loc[train_species],
                args,
                args.random_seed + 1000 * model_idx + fold,
                group_levels=GROUP_ORDER,
            )
            diagnostics = diagnostics.assign(
                fold=fold, n_train=len(train_species), n_test=len(test_species)
            )
            diagnostic_rows.extend(diagnostics.to_dict("records"))
            if args.save_idata:
                idata.to_netcdf(
                    args.output_dir / "fit_idata" / f"codon2_comp_cv_{model_name}_fold{fold}.nc"
                )
            scored = score_heldout_species(
                idata,
                model_name,
                counts.loc[test_species],
                baseline.loc[test_species],
                groups.loc[test_species],
                features,
                args.random_seed + 2000 * model_idx + fold,
            )
            scored["fold"] = fold
            species_rows.extend(scored.to_dict("records"))
            fold_rows.append(
                {
                    "model": model_name,
                    "fold": fold,
                    "n_train": len(train_species),
                    "n_test": len(test_species),
                    "elpd": float(scored["elpd"].sum()),
                    "test_species": ";".join(test_species),
                }
            )
            pd.DataFrame(species_rows).to_csv(species_score_path, index=False)
            pd.DataFrame(fold_rows).to_csv(fold_score_path, index=False)
            pd.DataFrame(diagnostic_rows).to_csv(diagnostics_path, index=False)
    species_scores = pd.DataFrame(species_rows)
    if not species_scores.empty:
        summary, pairwise = summarize_cv(species_scores)
        summary.to_csv(args.output_dir / "codon2_comp_cv_model_summary.csv", index=False)
        pairwise.to_csv(args.output_dir / "codon2_comp_cv_pairwise_differences.csv", index=False)
    print(f"Wrote codon-2 compositional CV outputs to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
