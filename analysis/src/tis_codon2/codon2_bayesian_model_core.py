"""Shared Bayesian codon-2 Dirichlet-multinomial model code.

The codon baseline is the product of species-specific CDS nucleotide
backgrounds at codon positions 1/2/3, normalized over sense codons. The
numbered model and cross-validation scripts both use these model definitions.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from codon_features import (
    AA_LEVELS,
    GROUP_ORDER,
    NME_COMPAT,
    NME_INCOMPAT_WITH_MET,
    NT_LEVELS,
    PSEUDOCOUNT,
    one_hot,
    smooth_distribution,
)
from tis_position_inputs import coding_phase_backgrounds


NARRATIVE_INTERVAL = 0.90


@dataclass(frozen=True)
class ModelSpec:
    """Feature switches for one nested codon-2 model."""

    name: str
    include_nt: bool
    include_aa: bool
    include_xcg: bool


MODEL_SPECS = {
    "phase_null": ModelSpec("phase_null", include_nt=False, include_aa=False, include_xcg=False),
    "nucleotide_site": ModelSpec(
        "nucleotide_site", include_nt=True, include_aa=False, include_xcg=False
    ),
    "amino_acid": ModelSpec("amino_acid", include_nt=False, include_aa=True, include_xcg=False),
    "nucleotide_site_plus_amino_acid": ModelSpec(
        "nucleotide_site_plus_amino_acid", include_nt=True, include_aa=True, include_xcg=False
    ),
    "extended_xcg": ModelSpec("extended_xcg", include_nt=True, include_aa=True, include_xcg=True),
}


def posterior_array(idata: az.InferenceData, var_name: str) -> np.ndarray:
    """Return a posterior variable as an array with samples in the first axis."""
    da = idata.posterior[var_name].stack(sample=("chain", "draw"))
    remaining_dims = [dim for dim in da.dims if dim != "sample"]
    return da.transpose("sample", *remaining_dims).to_numpy()


def summarize(values: np.ndarray, **labels: str | float | int) -> dict[str, str | float | int]:
    """Summarize posterior draws with medians, HDIs, and sign support."""
    flat = np.asarray(values, dtype=float).reshape(-1)
    hdi90 = az.hdi(flat, hdi_prob=0.90)
    hdi95 = az.hdi(flat, hdi_prob=0.95)
    return {
        **labels,
        "mean": float(np.mean(flat)),
        "median": float(np.median(flat)),
        "hdi90_low": float(hdi90[0]),
        "hdi90_high": float(hdi90[1]),
        "hdi95_low": float(hdi95[0]),
        "hdi95_high": float(hdi95[1]),
        "pr_gt0": float(np.mean(flat > 0)),
        "pr_lt0": float(np.mean(flat < 0)),
        "support_90": (
            "positive" if hdi90[0] > 0 else "negative" if hdi90[1] < 0 else "not_resolved"
        ),
    }


def weighted_variance(samples: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Calculate weighted variance for flattened species-by-codon arrays."""
    flat = samples.reshape(samples.shape[0], -1)
    w = weights.reshape(-1)
    w = w / w.sum()
    means = np.sum(flat * w[None, :], axis=1)
    return np.sum(w[None, :] * (flat - means[:, None]) ** 2, axis=1)


def weighted_variance_by_species(samples: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Calculate weighted variance separately for each species."""
    w = weights / weights.sum(axis=1, keepdims=True)
    means = np.sum(samples * w[None, :, :], axis=2)
    return np.sum(w[None, :, :] * (samples - means[:, :, None]) ** 2, axis=2)


def phase_product_baseline(
    cds_codon_usage: pd.DataFrame, codons: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the species-specific phase-product codon baseline."""
    phase_bgs = coding_phase_backgrounds(cds_codon_usage)
    rows = {}
    for species in cds_codon_usage.index:
        values = []
        for codon in codons:
            values.append(
                phase_bgs[1].loc[species, codon[0]]
                * phase_bgs[2].loc[species, codon[1]]
                * phase_bgs[3].loc[species, codon[2]]
            )
        probs = np.asarray(values, dtype=float)
        probs = probs / probs.sum()
        rows[species] = probs
    baseline = pd.DataFrame.from_dict(rows, orient="index", columns=codons)
    phase_long = []
    for phase, bg in phase_bgs.items():
        tmp = bg.copy()
        tmp.insert(0, "phase", phase)
        tmp.insert(0, "Species", tmp.index)
        phase_long.append(tmp.reset_index(drop=True))
    return baseline, pd.concat(phase_long, ignore_index=True)


def validate_phase_baseline(observed: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Check that the codon baseline matches observed species and codon columns."""
    rows = [
        {
            "check": "species_match",
            "status": "ok" if observed.index.equals(baseline.index) else "fail",
            "detail": "",
        },
        {
            "check": "codon_match",
            "status": "ok" if observed.columns.equals(baseline.columns) else "fail",
            "detail": "",
        },
        {
            "check": "rows_sum_to_one",
            "status": "ok" if np.allclose(baseline.sum(axis=1), 1.0) else "fail",
            "detail": f"max_abs_error={float(np.abs(baseline.sum(axis=1) - 1).max()):.6g}",
        },
        {
            "check": "probabilities_positive",
            "status": "ok" if bool((baseline > 0).all().all()) else "fail",
            "detail": f"min={float(baseline.min().min()):.6g}",
        },
    ]
    return pd.DataFrame(rows)


def grouped_effect(
    name: str,
    level_dim: str,
    group_dim: str,
    prior_scale: float,
    group_scale: float,
) -> tuple[pt.TensorVariable, pt.TensorVariable, pt.TensorVariable]:
    universal_raw = pm.Normal(f"{name}_universal_raw", 0.0, prior_scale, dims=level_dim)
    universal = pm.Deterministic(
        f"{name}_universal", universal_raw - pt.mean(universal_raw), dims=level_dim
    )
    tau = pm.HalfNormal(f"{name}_group_tau", group_scale)
    group_raw = pm.Normal(f"{name}_group_raw", 0.0, 1.0, dims=(group_dim, level_dim))
    group_dev = pm.Deterministic(
        f"{name}_group_deviation",
        (group_raw - pt.mean(group_raw, axis=1, keepdims=True)) * tau,
        dims=(group_dim, level_dim),
    )
    group_total = pm.Deterministic(
        f"{name}_group_total", universal[None, :] + group_dev, dims=(group_dim, level_dim)
    )
    return universal, group_dev, group_total


def build_model(
    spec: ModelSpec,
    counts: pd.DataFrame,
    baseline: pd.DataFrame,
    features: pd.DataFrame,
    groups: pd.Series,
    args: argparse.Namespace,
    group_levels: list[str] | None = None,
) -> pm.Model:
    """Build one nested codon-2 Dirichlet-multinomial model."""
    species = list(counts.index)
    codons = list(counts.columns)
    if group_levels is None:
        group_levels = [group for group in GROUP_ORDER if group in set(groups)]
    group_idx = groups.map({group: i for i, group in enumerate(group_levels)}).to_numpy(int)
    n4_design = one_hot(features["n4"], NT_LEVELS)
    n5_design = one_hot(features["n5"], NT_LEVELS)
    n6_design = one_hot(features["n6"], NT_LEVELS)
    aa_design = one_hot(features["aa"], AA_LEVELS)
    xcg = features["is_xcg"].to_numpy(float)
    observed_counts = counts.to_numpy(int)
    totals = observed_counts.sum(axis=1).astype(int)
    log_offset = np.log(smooth_distribution(baseline).loc[species, codons].to_numpy(float))

    coords = {
        "species": species,
        "codon": codons,
        "nt": NT_LEVELS,
        "aa": AA_LEVELS,
        "group": group_levels,
    }
    with pm.Model(coords=coords) as model:
        eta = pt.zeros((len(species), len(codons)))
        if spec.include_nt:
            n4_u, n4_dev, n4_total = grouped_effect(
                "n4", "nt", "group", args.prior_scale, args.group_scale
            )
            n5_u, n5_dev, n5_total = grouped_effect(
                "n5", "nt", "group", args.prior_scale, args.group_scale
            )
            n6_u, n6_dev, n6_total = grouped_effect(
                "n6", "nt", "group", args.prior_scale, args.group_scale
            )
            eta = eta + pt.dot(n4_total[group_idx, :], n4_design.T)
            eta = eta + pt.dot(n5_total[group_idx, :], n5_design.T)
            eta = eta + pt.dot(n6_total[group_idx, :], n6_design.T)
            pm.Deterministic(
                "eta_universal_nt",
                pt.dot(n4_u, n4_design.T) + pt.dot(n5_u, n5_design.T) + pt.dot(n6_u, n6_design.T),
                dims="codon",
            )
            pm.Deterministic(
                "eta_group_nt",
                pt.dot(n4_dev[group_idx, :], n4_design.T)
                + pt.dot(n5_dev[group_idx, :], n5_design.T)
                + pt.dot(n6_dev[group_idx, :], n6_design.T),
                dims=("species", "codon"),
            )
        if spec.include_aa:
            aa_u, aa_dev, aa_total = grouped_effect(
                "aa", "aa", "group", args.prior_scale, args.group_scale
            )
            eta = eta + pt.dot(aa_total[group_idx, :], aa_design.T)
            compat_idx = np.array([AA_LEVELS.index(aa) for aa in NME_COMPAT])
            incompat_idx = np.array([AA_LEVELS.index(aa) for aa in NME_INCOMPAT_WITH_MET])
            pm.Deterministic(
                "nme_universal_contrast", pt.mean(aa_u[compat_idx]) - pt.mean(aa_u[incompat_idx])
            )
            pm.Deterministic(
                "nme_group_total",
                pt.mean(aa_total[:, compat_idx], axis=1)
                - pt.mean(aa_total[:, incompat_idx], axis=1),
                dims="group",
            )
            pm.Deterministic("eta_universal_aa", pt.dot(aa_u, aa_design.T), dims="codon")
            pm.Deterministic(
                "eta_group_aa", pt.dot(aa_dev[group_idx, :], aa_design.T), dims=("species", "codon")
            )
        if spec.include_xcg:
            xcg_effect = pm.Normal("xcg_effect", 0.0, 0.5 * args.prior_scale)
            eta = eta + xcg_effect * xcg[None, :]
        pi = pm.Deterministic(
            "pi", pm.math.softmax(log_offset + eta, axis=1), dims=("species", "codon")
        )
        pm.Deterministic("eta", eta, dims=("species", "codon"))
        log_kappa_mu = pm.Normal("log_kappa_mu", np.log(1000.0), 1.5)
        log_kappa_sigma = pm.HalfNormal("log_kappa_sigma", 0.75)
        log_kappa_raw = pm.Normal("log_kappa_raw", 0.0, 1.0, dims="species")
        kappa = pm.Deterministic(
            "kappa", pt.exp(log_kappa_mu + log_kappa_sigma * log_kappa_raw), dims="species"
        )
        pm.DirichletMultinomial(
            "counts",
            n=totals,
            a=pi * kappa[:, None],
            observed=observed_counts,
            dims=("species", "codon"),
        )
    return model


def fit_model(
    spec: ModelSpec,
    counts: pd.DataFrame,
    baseline: pd.DataFrame,
    features: pd.DataFrame,
    groups: pd.Series,
    args: argparse.Namespace,
    seed: int,
    group_levels: list[str] | None = None,
) -> tuple[az.InferenceData, dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Fit one codon-2 model and return posterior metrics and diagnostics."""
    model = build_model(spec, counts, baseline, features, groups, args, group_levels=group_levels)
    with model:
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            random_seed=seed,
            progressbar=args.progressbar,
            nuts={"target_accept": args.target_accept, "max_treedepth": args.max_treedepth},
            idata_kwargs={"log_likelihood": True},
        )
    pi_samples = posterior_array(idata, "pi")
    obs_freq = counts.to_numpy(float) + PSEUDOCOUNT
    obs_freq = obs_freq / obs_freq.sum(axis=1, keepdims=True)
    baseline_probs = smooth_distribution(baseline).loc[counts.index, counts.columns].to_numpy(float)
    obs_lr = np.log2(obs_freq / baseline_probs)
    fit_lr = np.log2(pi_samples / baseline_probs[None, :, :])
    weights = 0.5 * (obs_freq + baseline_probs)
    residual = obs_lr[None, :, :] - fit_lr
    global_r2 = weighted_variance(fit_lr, weights) / (
        weighted_variance(fit_lr, weights) + weighted_variance(residual, weights)
    )
    global_mse = np.average(
        residual.reshape(residual.shape[0], -1) ** 2, weights=weights.reshape(-1), axis=1
    )
    species_r2 = weighted_variance_by_species(fit_lr, weights) / (
        weighted_variance_by_species(fit_lr, weights)
        + weighted_variance_by_species(residual, weights)
    )
    species_mse = np.sum(
        weights[None, :, :] / weights.sum(axis=1)[None, :, None] * residual**2, axis=2
    )
    metrics = {
        "r2": global_r2,
        "weighted_mse": global_mse,
        "species_r2": species_r2,
        "species_mse": species_mse,
    }
    var_names = [
        name
        for name in idata.posterior.data_vars
        if name not in {"pi", "eta", "eta_group_nt", "eta_group_aa"}
    ]
    diag = az.summary(idata, var_names=var_names, kind="diagnostics")
    diagnostics = pd.DataFrame(
        [
            {
                "model": spec.name,
                "max_r_hat": float(diag["r_hat"].max()),
                "min_ess_bulk": float(diag["ess_bulk"].min()),
                "min_ess_tail": float(diag["ess_tail"].min()),
                "divergences": int(idata.sample_stats["diverging"].sum().item()),
                "max_tree_depth": int(idata.sample_stats["tree_depth"].max().item()),
                "n_at_max_tree_depth": int(
                    (idata.sample_stats["tree_depth"] >= args.max_treedepth).sum().item()
                ),
            }
        ]
    )
    species_rows = []
    for species_idx, species_name in enumerate(counts.index):
        species_rows.append(
            summarize(
                species_r2[:, species_idx],
                model=spec.name,
                Species=species_name,
                group=groups.loc[species_name],
                quantity="species_weighted_logratio_r2",
            )
        )
        species_rows.append(
            summarize(
                species_mse[:, species_idx],
                model=spec.name,
                Species=species_name,
                group=groups.loc[species_name],
                quantity="species_weighted_logratio_mse",
            )
        )
    return idata, metrics, diagnostics, pd.DataFrame(species_rows)


def summarize_model_comparison(metrics_by_model: dict[str, dict[str, np.ndarray]]) -> pd.DataFrame:
    """Summarize in-sample model-fit metrics for all fitted codon-2 models."""
    rows = []
    for model, metrics in metrics_by_model.items():
        rows.append(summarize(metrics["r2"], model=model, quantity="weighted_logratio_r2"))
        rows.append(
            summarize(metrics["weighted_mse"], model=model, quantity="weighted_logratio_mse")
        )
    return pd.DataFrame(rows)


def summarize_commonality(
    metrics_by_model: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition fitted codon-2 structure into nucleotide, amino-acid, and shared parts."""
    required = {"phase_null", "nucleotide_site", "amino_acid", "nucleotide_site_plus_amino_acid"}
    if not required.issubset(metrics_by_model):
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(260530)
    n = min(len(metrics_by_model[name]["r2"]) for name in required)
    aligned = {
        name: metrics_by_model[name]["r2"][
            rng.choice(len(metrics_by_model[name]["r2"]), size=n, replace=False)
        ]
        for name in required
    }
    total = aligned["nucleotide_site_plus_amino_acid"] - aligned["phase_null"]
    unique_nt = aligned["nucleotide_site_plus_amino_acid"] - aligned["amino_acid"]
    unique_aa = aligned["nucleotide_site_plus_amino_acid"] - aligned["nucleotide_site"]
    shared = (
        aligned["nucleotide_site"]
        + aligned["amino_acid"]
        - aligned["nucleotide_site_plus_amino_acid"]
        - aligned["phase_null"]
    )
    rows = []
    for name, label, values in [
        (
            "total_nt_plus_aa",
            "Total fit improvement from nucleotide-site + amino-acid terms",
            total,
        ),
        (
            "unique_nucleotide_site",
            "Unique nucleotide-site contribution beyond amino-acid terms",
            unique_nt,
        ),
        (
            "unique_amino_acid",
            "Unique amino-acid contribution beyond nucleotide-site terms",
            unique_aa,
        ),
        ("shared_overlap", "Shared nucleotide-site/amino-acid contribution", shared),
    ]:
        rows.append(summarize(values, name=name, label=label, component="commonality_r2"))
        if name != "total_nt_plus_aa":
            rows.append(
                summarize(
                    values / np.where(total == 0, np.nan, total),
                    name=f"{name}_fraction",
                    label=f"{label} as fraction of total",
                    component="commonality_fraction",
                )
            )

    n_species = metrics_by_model["phase_null"]["species_r2"].shape[1]
    species_rows = []
    for species_idx in range(n_species):
        aligned_species = {
            name: metrics_by_model[name]["species_r2"][:, species_idx][
                rng.choice(metrics_by_model[name]["species_r2"].shape[0], size=n, replace=False)
            ]
            for name in required
        }
        total_s = aligned_species["nucleotide_site_plus_amino_acid"] - aligned_species["phase_null"]
        unique_nt_s = (
            aligned_species["nucleotide_site_plus_amino_acid"] - aligned_species["amino_acid"]
        )
        unique_aa_s = (
            aligned_species["nucleotide_site_plus_amino_acid"] - aligned_species["nucleotide_site"]
        )
        shared_s = (
            aligned_species["nucleotide_site"]
            + aligned_species["amino_acid"]
            - aligned_species["nucleotide_site_plus_amino_acid"]
            - aligned_species["phase_null"]
        )
        species_rows.append((species_idx, "total_nt_plus_aa", total_s))
        species_rows.append((species_idx, "unique_nucleotide_site", unique_nt_s))
        species_rows.append((species_idx, "unique_amino_acid", unique_aa_s))
        species_rows.append((species_idx, "shared_overlap", shared_s))
    return pd.DataFrame(rows), pd.DataFrame(
        species_rows, columns=["species_idx", "name", "samples"]
    )


def summarize_coefficients(
    idata: az.InferenceData, groups: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize universal and group-level codon-2 coefficients."""
    rows = []
    contrast_rows = []
    if "n4_universal" in idata.posterior:
        for var_name, position in [("n4", "+4"), ("n5", "+5"), ("n6", "+6")]:
            universal = posterior_array(idata, f"{var_name}_universal")
            group_total = posterior_array(idata, f"{var_name}_group_total")
            for level_idx, nt in enumerate(NT_LEVELS):
                rows.append(
                    summarize(
                        universal[:, level_idx],
                        scope="universal",
                        group="",
                        component="nucleotide_site",
                        label=f"{position}{nt}",
                        variable=f"{var_name}_{nt}",
                    )
                )
                for group_idx, group in enumerate(groups):
                    rows.append(
                        summarize(
                            group_total[:, group_idx, level_idx],
                            scope="group_total",
                            group=group,
                            component="nucleotide_site",
                            label=f"{position}{nt}",
                            variable=f"{var_name}_{nt}",
                        )
                    )
            focal = ["G", "T"] if position == "+4" else ["C"] if position == "+5" else ["G"]
            for nt in focal:
                idx = NT_LEVELS.index(nt)
                for i, g1 in enumerate(groups):
                    for j, g2 in enumerate(groups):
                        if j <= i:
                            continue
                        contrast_rows.append(
                            summarize(
                                group_total[:, i, idx] - group_total[:, j, idx],
                                contrast=f"{g1} - {g2}",
                                component="nucleotide_site",
                                label=f"{position}{nt}",
                            )
                        )
    if "aa_universal" in idata.posterior:
        universal = posterior_array(idata, "aa_universal")
        group_total = posterior_array(idata, "aa_group_total")
        for aa_idx, aa in enumerate(AA_LEVELS):
            rows.append(
                summarize(
                    universal[:, aa_idx],
                    scope="universal",
                    group="",
                    component="amino_acid",
                    label=aa,
                    variable=f"aa_{aa}",
                )
            )
            for group_idx, group in enumerate(groups):
                rows.append(
                    summarize(
                        group_total[:, group_idx, aa_idx],
                        scope="group_total",
                        group=group,
                        component="amino_acid",
                        label=aa,
                        variable=f"aa_{aa}",
                    )
                )
        if "nme_universal_contrast" in idata.posterior:
            rows.append(
                summarize(
                    posterior_array(idata, "nme_universal_contrast"),
                    scope="universal",
                    group="",
                    component="contrast",
                    label="NME compatible - incompatible",
                    variable="nme",
                )
            )
            nme_group = posterior_array(idata, "nme_group_total")
            for group_idx, group in enumerate(groups):
                rows.append(
                    summarize(
                        nme_group[:, group_idx],
                        scope="group_total",
                        group=group,
                        component="contrast",
                        label="NME compatible - incompatible",
                        variable="nme",
                    )
                )
    if "xcg_effect" in idata.posterior:
        rows.append(
            summarize(
                posterior_array(idata, "xcg_effect"),
                scope="universal",
                group="",
                component="specific",
                label="XCG indicator",
                variable="xcg",
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(contrast_rows)
