#!/usr/bin/env python3
"""Compositional Bayesian logistic-normal model for TIS site patterns.

This is the inferential counterpart to Eq. 5 in the manuscript.  Background
correction is represented in ilr coordinates:

    ilr(pi_observed) = ilr(background) + ilr(m_site)

where m_site is the background-corrected site pattern.
"""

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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import seaborn as sns

from codon_features import GROUP_ORDER, SPECIES_GROUPS, parse_sequence_counts
from interval_draws import write_draw_matrix
from tree_utils import apply_tip_map, list_tips, phylogenetic_correlation, read_newick_tree
from tis_position_inputs import (
    NT_LEVELS,
    POSITION_ORDER,
    UPSTREAM_POSITIONS,
    assemble_model_table,
    build_validation,
    coding_phase_backgrounds,
    format_position,
    read_position_counts,
    read_upstream_background_counts,
    reconstruct_codon2_position_counts,
)


ILR_DIM = 3
NARRATIVE_INTERVAL = 0.90


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run compositional Bayesian TIS site-pattern model."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--position-counts", type=Path, default=Path("tis_position_counts.csv"))
    parser.add_argument(
        "--upstream-background-counts", type=Path, default=Path("upstream_background_counts.csv")
    )
    parser.add_argument(
        "--species-metadata",
        type=Path,
        default=None,
        help="Processed CSV/TSV with species and TIS sequence counts.",
    )
    parser.add_argument("--sequence-counts-tex", type=Path, default=Path("elsarticle-main.tex"))
    parser.add_argument("--tree", type=Path, default=Path("species_tree.nwk"))
    parser.add_argument("--tip-map", type=Path, default=Path("species_tree_tip_map.csv"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/bayesian_tis_position_model")
    )
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument("--max-treedepth", type=int, default=14)
    parser.add_argument("--random-seed", type=int, default=260530)
    parser.add_argument("--prior-scale", type=float, default=1.0)
    parser.add_argument("--group-scale", type=float, default=0.5)
    parser.add_argument("--species-scale", type=float, default=0.5)
    parser.add_argument("--progressbar", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-save-idata", action="store_true")
    return parser.parse_args()


def helmert_basis(k: int = 4) -> np.ndarray:
    """Return an orthonormal ilr basis as K x (K-1) columns."""
    basis = np.zeros((k, k - 1), dtype=float)
    for j in range(1, k):
        basis[:j, j - 1] = 1.0 / np.sqrt(j * (j + 1))
        basis[j, j - 1] = -j / np.sqrt(j * (j + 1))
    return basis


ILR_BASIS = helmert_basis(4)


def closure(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / values.sum(axis=axis, keepdims=True)


def softmax_np(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum(axis=axis, keepdims=True)


def ilr_from_comp(comp: np.ndarray) -> np.ndarray:
    return np.log(comp) @ ILR_BASIS


def comp_from_ilr(ilr: np.ndarray) -> np.ndarray:
    return softmax_np(ilr @ ILR_BASIS.T, axis=-1)


def clr_from_ilr(ilr: np.ndarray) -> np.ndarray:
    return ilr @ ILR_BASIS.T


def posterior_array(idata: az.InferenceData, var_name: str) -> np.ndarray:
    da = idata.posterior[var_name].stack(sample=("chain", "draw"))
    remaining_dims = [dim for dim in da.dims if dim != "sample"]
    return da.transpose("sample", *remaining_dims).to_numpy()


def summarize(values: np.ndarray, **labels: str | float | int) -> dict[str, str | float | int]:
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


def read_tree_correlation(
    species: list[str], tree_path: Path, tip_map_path: Path
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Read the species tree and return a correlation matrix in analysis order."""
    effects = pd.DataFrame({"Species": species})
    effects, substitutions = apply_tip_map(effects, tip_map_path)
    tree = read_newick_tree(tree_path)
    tips = list_tips(tree)
    missing = sorted(set(effects["tree_tip"]).difference(tips))
    if missing:
        raise ValueError(f"Mapped tips missing from tree: {missing}")
    corr = phylogenetic_correlation(tree, effects["tree_tip"].tolist())
    validation = pd.DataFrame(
        [
            {"check": "n_species", "status": "ok", "detail": str(len(species))},
            {"check": "n_tree_tips", "status": "ok", "detail": str(len(tips))},
            {"check": "mapped_tips_missing_from_tree", "status": "ok", "detail": ""},
            {
                "check": "same_genus_substitutions",
                "status": "ok" if substitutions.empty else "warning",
                "detail": str(len(substitutions)),
            },
            {
                "check": "phylogenetic_correlation_min_eigenvalue",
                "status": "ok",
                "detail": f"{np.linalg.eigvalsh(corr).min():.6g}",
            },
        ]
    )
    return corr, validation, substitutions


def validate_eq5(model_table: pd.DataFrame) -> pd.DataFrame:
    """Check that the background correction reconstructs observed compositions."""
    count_cols = [f"{nt}_count" for nt in NT_LEVELS]
    bg_cols = [f"b_{nt}" for nt in NT_LEVELS]
    x = closure(model_table[count_cols].to_numpy(float), axis=1)
    b = model_table[bg_cols].to_numpy(float)
    m = closure(x / b, axis=1)
    reconstructed_x = closure(m * b, axis=1)
    ilr_m = ilr_from_comp(x) - ilr_from_comp(b)
    m_from_ilr = comp_from_ilr(ilr_m)
    return pd.DataFrame(
        [
            {
                "check": "eq5_closure_reconstructs_observed",
                "status": "ok",
                "detail": f"max_abs_error={np.abs(reconstructed_x - x).max():.6g}",
            },
            {
                "check": "eq5_ilr_subtraction_matches_closure",
                "status": "ok",
                "detail": f"max_abs_error={np.abs(m_from_ilr - m).max():.6g}",
            },
            {
                "check": "observed_frequencies_positive",
                "status": "ok" if bool((x > 0).all()) else "warning",
                "detail": f"min={x.min():.6g}",
            },
            {
                "check": "background_frequencies_positive",
                "status": "ok" if bool((b > 0).all()) else "fail",
                "detail": f"min={b.min():.6g}",
            },
        ]
    )


def build_model(model_table: pd.DataFrame, corr: np.ndarray, args: argparse.Namespace) -> pm.Model:
    """Build the TIS logistic-normal multinomial model used for fitting."""
    species = list(model_table["species"].cat.categories)
    positions = [format_position(pos) for pos in POSITION_ORDER]
    group_levels = [group for group in GROUP_ORDER if group in set(model_table["group"])]
    species_idx = model_table["species"].cat.codes.to_numpy(int)
    position_idx = (
        model_table["position"].map({pos: i for i, pos in enumerate(POSITION_ORDER)}).to_numpy(int)
    )
    group_idx = (
        model_table["group"].map({group: i for i, group in enumerate(group_levels)}).to_numpy(int)
    )
    counts = model_table[[f"{nt}_count" for nt in NT_LEVELS]].to_numpy(int)
    totals = counts.sum(axis=1).astype(int)
    bg = model_table[[f"b_{nt}" for nt in NT_LEVELS]].to_numpy(float)
    bg_ilr = ilr_from_comp(bg)
    corr = np.asarray(corr, dtype=float)
    ident = np.eye(len(species))

    coords = {
        "observation": np.arange(len(model_table)),
        "species": species,
        "position": positions,
        "ilr": [f"ilr{i + 1}" for i in range(ILR_DIM)],
        "nt": NT_LEVELS,
        "group": group_levels,
    }
    with pm.Model(coords=coords) as model:
        universal = pm.Normal("site_universal_ilr", 0.0, args.prior_scale, dims=("position", "ilr"))
        group_tau = pm.HalfNormal("site_group_tau", args.group_scale, dims=("position", "ilr"))
        group_raw = pm.Normal("site_group_raw", 0.0, 1.0, dims=("group", "position", "ilr"))
        group_dev = pm.Deterministic(
            "site_group_deviation_ilr",
            (group_raw - pt.mean(group_raw, axis=0, keepdims=True)) * group_tau[None, :, :],
            dims=("group", "position", "ilr"),
        )
        group_total = pm.Deterministic(
            "site_group_total_ilr",
            universal[None, :, :] + group_dev,
            dims=("group", "position", "ilr"),
        )

        lambda_phylo = pm.Beta("lambda_phylo", 1.0, 1.0)
        c_lambda = lambda_phylo * corr + (1.0 - lambda_phylo) * ident
        l_phylo = pt.linalg.cholesky(c_lambda + ident * 1e-6)
        trait_chol, trait_corr, trait_stds = pm.LKJCholeskyCov(
            "species_ilr_trait",
            n=ILR_DIM,
            eta=2.0,
            sd_dist=pm.HalfNormal.dist(args.species_scale),
            compute_corr=True,
        )
        position_species_scale = pm.HalfNormal(
            "position_species_scale", args.species_scale, dims="position"
        )
        species_raw = pm.Normal("species_raw", 0.0, 1.0, dims=("position", "species", "ilr"))
        phylo_part = pt.tensordot(l_phylo, species_raw, axes=[[1], [1]]).dimshuffle(1, 0, 2)
        phylo_trait = pt.tensordot(phylo_part, trait_chol.T, axes=[[2], [0]])
        species_effect = pm.Deterministic(
            "site_species_effect_ilr",
            phylo_trait * position_species_scale[:, None, None],
            dims=("position", "species", "ilr"),
        )

        corrected_ilr = pm.Deterministic(
            "corrected_ilr",
            group_total[group_idx, position_idx, :] + species_effect[position_idx, species_idx, :],
            dims=("observation", "ilr"),
        )
        observed_ilr = bg_ilr + corrected_ilr
        logits = pt.dot(observed_ilr, ILR_BASIS.T)
        pi = pm.Deterministic("pi", pm.math.softmax(logits, axis=1), dims=("observation", "nt"))
        pm.Multinomial("counts", n=totals, p=pi, observed=counts, dims=("observation", "nt"))
    return model


def fit_model(
    model_table: pd.DataFrame, corr: np.ndarray, args: argparse.Namespace
) -> tuple[az.InferenceData, pd.DataFrame]:
    """Sample the TIS model and return posterior draws plus diagnostics."""
    model = build_model(model_table, corr, args)
    with model:
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            random_seed=args.random_seed,
            progressbar=args.progressbar,
            nuts={"target_accept": args.target_accept, "max_treedepth": args.max_treedepth},
            idata_kwargs={"log_likelihood": True},
        )
    var_names = [
        "site_universal_ilr",
        "site_group_tau",
        "site_group_total_ilr",
        "lambda_phylo",
        "position_species_scale",
        "species_ilr_trait_stds",
    ]
    diag = az.summary(idata, var_names=var_names, kind="diagnostics")
    diagnostics = pd.DataFrame(
        [
            {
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
    return idata, diagnostics


def aitchison_distance(clr_a: np.ndarray, clr_b: np.ndarray) -> np.ndarray:
    diff = clr_a - clr_b
    return np.sqrt(np.sum(diff * diff, axis=-1))


def summarize_site_outputs(
    idata: az.InferenceData, model_table: pd.DataFrame, groups: list[str]
) -> dict[str, pd.DataFrame]:
    """Summarize posterior TIS effects, corrected frequencies, and contrasts."""
    universal_ilr = posterior_array(idata, "site_universal_ilr")
    group_total_ilr = posterior_array(idata, "site_group_total_ilr")
    species_effect_ilr = posterior_array(idata, "site_species_effect_ilr")
    corrected_ilr = posterior_array(idata, "corrected_ilr")
    n_samples = universal_ilr.shape[0]

    universal_clr = clr_from_ilr(universal_ilr)
    group_clr = clr_from_ilr(group_total_ilr)
    corrected_freq_universal = comp_from_ilr(universal_ilr)
    corrected_freq_group = comp_from_ilr(group_total_ilr)

    coeff_rows = []
    freq_rows = []
    for pos_idx, position in enumerate(POSITION_ORDER):
        pos_label = format_position(position)
        for nt_idx, nt in enumerate(NT_LEVELS):
            vals = universal_clr[:, pos_idx, nt_idx]
            coeff_rows.append(
                summarize(
                    vals,
                    scope="universal",
                    group="",
                    position=position,
                    position_label=pos_label,
                    nt=nt,
                    quantity="clr_tilt_loge",
                )
            )
            coeff_rows.append(
                summarize(
                    vals / np.log(2),
                    scope="universal",
                    group="",
                    position=position,
                    position_label=pos_label,
                    nt=nt,
                    quantity="clr_tilt_log2",
                )
            )
            freq_rows.append(
                summarize(
                    corrected_freq_universal[:, pos_idx, nt_idx],
                    scope="universal",
                    group="",
                    position=position,
                    position_label=pos_label,
                    nt=nt,
                    quantity="corrected_frequency",
                )
            )
            for group_idx, group in enumerate(groups):
                vals = group_clr[:, group_idx, pos_idx, nt_idx]
                coeff_rows.append(
                    summarize(
                        vals,
                        scope="group_total",
                        group=group,
                        position=position,
                        position_label=pos_label,
                        nt=nt,
                        quantity="clr_tilt_loge",
                    )
                )
                coeff_rows.append(
                    summarize(
                        vals / np.log(2),
                        scope="group_total",
                        group=group,
                        position=position,
                        position_label=pos_label,
                        nt=nt,
                        quantity="clr_tilt_log2",
                    )
                )
                freq_rows.append(
                    summarize(
                        corrected_freq_group[:, group_idx, pos_idx, nt_idx],
                        scope="group_total",
                        group=group,
                        position=position,
                        position_label=pos_label,
                        nt=nt,
                        quantity="corrected_frequency",
                    )
                )

    purine_idx = np.array([NT_LEVELS.index("A"), NT_LEVELS.index("G")])
    pyrimidine_idx = np.array([NT_LEVELS.index("T"), NT_LEVELS.index("C")])
    contrast_rows = []
    for pos_idx, position in enumerate(POSITION_ORDER):
        pos_label = format_position(position)
        universal_ry = universal_clr[:, pos_idx, purine_idx].mean(axis=1) - universal_clr[
            :, pos_idx, pyrimidine_idx
        ].mean(axis=1)
        contrast_rows.append(
            summarize(
                universal_ry,
                scope="universal",
                group="",
                position=position,
                position_label=pos_label,
                contrast="R_minus_Y",
                quantity="clr_tilt_loge",
            )
        )
        contrast_rows.append(
            summarize(
                universal_ry / np.log(2),
                scope="universal",
                group="",
                position=position,
                position_label=pos_label,
                contrast="R_minus_Y",
                quantity="clr_tilt_log2",
            )
        )
        for group_idx, group in enumerate(groups):
            group_ry = group_clr[:, group_idx, pos_idx, purine_idx].mean(axis=1) - group_clr[
                :, group_idx, pos_idx, pyrimidine_idx
            ].mean(axis=1)
            contrast_rows.append(
                summarize(
                    group_ry,
                    scope="group_total",
                    group=group,
                    position=position,
                    position_label=pos_label,
                    contrast="R_minus_Y",
                    quantity="clr_tilt_loge",
                )
            )
            contrast_rows.append(
                summarize(
                    group_ry / np.log(2),
                    scope="group_total",
                    group=group,
                    position=position,
                    position_label=pos_label,
                    contrast="R_minus_Y",
                    quantity="clr_tilt_log2",
                )
            )

    focal_nt = [(4, "G"), (4, "T"), (5, "C"), (6, "G"), (7, "G")]
    for position, nt in focal_nt:
        pos_idx = POSITION_ORDER.index(position)
        nt_idx = NT_LEVELS.index(nt)
        for i, g1 in enumerate(groups):
            for j, g2 in enumerate(groups):
                if j <= i:
                    continue
                diff = group_clr[:, i, pos_idx, nt_idx] - group_clr[:, j, pos_idx, nt_idx]
                contrast_rows.append(
                    summarize(
                        diff,
                        scope="group_contrast",
                        group=f"{g1} - {g2}",
                        position=position,
                        position_label=format_position(position),
                        contrast=f"{nt}_tilt",
                        quantity="clr_tilt_loge",
                    )
                )
                contrast_rows.append(
                    summarize(
                        diff / np.log(2),
                        scope="group_contrast",
                        group=f"{g1} - {g2}",
                        position=position,
                        position_label=format_position(position),
                        contrast=f"{nt}_tilt",
                        quantity="clr_tilt_log2",
                    )
                )

    dominant_rows = []
    for pos_idx, position in enumerate(POSITION_ORDER):
        pos_label = format_position(position)
        winners = np.argmax(corrected_freq_universal[:, pos_idx, :], axis=1)
        for nt_idx, nt in enumerate(NT_LEVELS):
            dominant_rows.append(
                {
                    "scope": "universal",
                    "group": "",
                    "position": position,
                    "position_label": pos_label,
                    "nt": nt,
                    "pr_largest_corrected_frequency": float(np.mean(winners == nt_idx)),
                }
            )
        for group_idx, group in enumerate(groups):
            winners = np.argmax(corrected_freq_group[:, group_idx, pos_idx, :], axis=1)
            for nt_idx, nt in enumerate(NT_LEVELS):
                dominant_rows.append(
                    {
                        "scope": "group_total",
                        "group": group,
                        "position": position,
                        "position_label": pos_label,
                        "nt": nt,
                        "pr_largest_corrected_frequency": float(np.mean(winners == nt_idx)),
                    }
                )

    group_distance_rows = []
    group_clr_flat = group_clr.reshape(n_samples, len(groups), -1, 4)
    for i, g1 in enumerate(groups):
        for j, g2 in enumerate(groups):
            if j <= i:
                continue
            per_pos = aitchison_distance(group_clr_flat[:, i, :, :], group_clr_flat[:, j, :, :])
            total_distance = per_pos.sum(axis=1)
            group_distance_rows.append(
                summarize(
                    total_distance,
                    scope="group_pair",
                    group=f"{g1} - {g2}",
                    quantity="summed_position_aitchison",
                )
            )
            for pos_idx, position in enumerate(POSITION_ORDER):
                group_distance_rows.append(
                    summarize(
                        per_pos[:, pos_idx],
                        scope="group_pair",
                        group=f"{g1} - {g2}",
                        position=position,
                        position_label=format_position(position),
                        quantity="position_aitchison",
                    )
                )

    species = list(model_table["species"].cat.categories)
    species_groups = pd.Series(
        {species_name: SPECIES_GROUPS[species_name] for species_name in species}
    )
    obs_species_idx = model_table["species"].cat.codes.to_numpy(int)
    obs_position_idx = (
        model_table["position"].map({pos: i for i, pos in enumerate(POSITION_ORDER)}).to_numpy(int)
    )
    # Build species-position corrected clr from group total plus species residual.
    group_by_species = np.array([groups.index(SPECIES_GROUPS[name]) for name in species])
    species_pattern_ilr = group_total_ilr[:, group_by_species, :, :] + np.swapaxes(
        species_effect_ilr, 1, 2
    )
    species_pattern_clr = clr_from_ilr(species_pattern_ilr)
    species_distance_rows = []
    for group in groups:
        idx = [
            i for i, species_name in enumerate(species) if species_groups.loc[species_name] == group
        ]
        if len(idx) < 2:
            continue
        distances = []
        for a_i, a in enumerate(idx):
            for b in idx[a_i + 1 :]:
                distances.append(
                    aitchison_distance(
                        species_pattern_clr[:, a, :, :], species_pattern_clr[:, b, :, :]
                    ).sum(axis=1)
                )
        species_distance_rows.append(
            summarize(
                np.mean(np.stack(distances, axis=1), axis=1),
                scope="within_group_species",
                group=group,
                quantity="mean_summed_position_aitchison",
            )
        )
    for i, g1 in enumerate(groups):
        for j, g2 in enumerate(groups):
            if j <= i:
                continue
            idx1 = [
                k
                for k, species_name in enumerate(species)
                if species_groups.loc[species_name] == g1
            ]
            idx2 = [
                k
                for k, species_name in enumerate(species)
                if species_groups.loc[species_name] == g2
            ]
            distances = []
            for a in idx1:
                for b in idx2:
                    distances.append(
                        aitchison_distance(
                            species_pattern_clr[:, a, :, :], species_pattern_clr[:, b, :, :]
                        ).sum(axis=1)
                    )
            species_distance_rows.append(
                summarize(
                    np.mean(np.stack(distances, axis=1), axis=1),
                    scope="between_group_species",
                    group=f"{g1} - {g2}",
                    quantity="mean_summed_position_aitchison",
                )
            )

    component_rows = []
    group_dev_ilr = posterior_array(idata, "site_group_deviation_ilr")
    species_effect = posterior_array(idata, "site_species_effect_ilr")
    total_species_ilr = species_pattern_ilr
    total_var = np.mean(
        np.sum(
            (total_species_ilr - total_species_ilr.mean(axis=(1, 2), keepdims=True)) ** 2, axis=3
        ),
        axis=(1, 2),
    )
    universal_var = np.mean(
        np.sum((universal_ilr - universal_ilr.mean(axis=1, keepdims=True)) ** 2, axis=2), axis=1
    )
    group_var = np.mean(np.sum(group_dev_ilr**2, axis=3), axis=(1, 2))
    species_var = np.mean(np.sum(species_effect**2, axis=3), axis=(1, 2))
    for name, values in [
        ("universal_position_pattern", universal_var),
        ("group_deviation", group_var),
        ("species_phylogenetic_residual", species_var),
        ("total_species_pattern", total_var),
    ]:
        component_rows.append(summarize(values, component=name, quantity="mean_squared_ilr_norm"))
        if name != "total_species_pattern":
            component_rows.append(
                summarize(
                    values / np.where(total_var == 0, np.nan, total_var),
                    component=name,
                    quantity="fraction_of_total_species_pattern",
                )
            )

    lambda_rows = [
        summarize(
            posterior_array(idata, "lambda_phylo"), parameter="lambda_phylo", quantity="posterior"
        )
    ]

    # Silence lint complaints and provide useful audit columns in case dimensions change.
    _ = obs_species_idx, obs_position_idx
    return {
        "coefficients": pd.DataFrame(coeff_rows),
        "corrected_frequencies": pd.DataFrame(freq_rows),
        "contrasts": pd.DataFrame(contrast_rows),
        "dominant_nucleotide": pd.DataFrame(dominant_rows),
        "group_aitchison_distances": pd.DataFrame(group_distance_rows),
        "species_aitchison_distances": pd.DataFrame(species_distance_rows),
        "component_variance": pd.DataFrame(component_rows),
        "phylo": pd.DataFrame(lambda_rows),
    }


def export_interval_draws(output_dir: Path, idata: az.InferenceData, groups: list[str]) -> None:
    """Write posterior draw matrices for the bayesplot interval figures."""
    draw_dir = output_dir / "mcmc_interval_draws"
    universal_ilr = posterior_array(idata, "site_universal_ilr")
    group_ilr = posterior_array(idata, "site_group_total_ilr")
    universal_clr_log2 = clr_from_ilr(universal_ilr) / np.log(2)
    group_clr_log2 = clr_from_ilr(group_ilr) / np.log(2)
    nt_index = {nt: idx for idx, nt in enumerate(NT_LEVELS)}
    pos_index = {position: idx for idx, position in enumerate(POSITION_ORDER)}

    focal = [(-3, "A"), (-3, "G"), (4, "G"), (4, "T"), (5, "C")]
    write_draw_matrix(
        draw_dir / "tis_universal_focal_tilts_draws.csv",
        {
            f"{format_position(position)}{nt}": universal_clr_log2[
                :, pos_index[position], nt_index[nt]
            ]
            for position, nt in focal
        },
    )

    purines = [nt_index["A"], nt_index["G"]]
    pyrimidines = [nt_index["T"], nt_index["C"]]
    neg3_idx = pos_index[-3]
    neg3_columns = {
        "Global": universal_clr_log2[:, neg3_idx, purines].mean(axis=1)
        - universal_clr_log2[:, neg3_idx, pyrimidines].mean(axis=1)
    }
    for group_idx, group in enumerate(groups):
        neg3_columns[group] = (
            group_clr_log2[:, group_idx, neg3_idx, purines].mean(axis=1)
            - group_clr_log2[:, group_idx, neg3_idx, pyrimidines].mean(axis=1)
        )
    write_draw_matrix(draw_dir / "tis_neg3_purine_draws.csv", neg3_columns)


def write_plots(output_dir: Path, outputs: dict[str, pd.DataFrame]) -> None:
    """Write the component plots made directly from TIS posterior summaries."""
    sns.set_theme(style="whitegrid")
    coefficients = outputs["coefficients"]
    contrasts = outputs["contrasts"]
    frequencies = outputs["corrected_frequencies"]

    universal_freq = frequencies.loc[
        (frequencies["scope"] == "universal") & (frequencies["quantity"] == "corrected_frequency")
    ].copy()
    if not universal_freq.empty:
        pivot = universal_freq.pivot(index="nt", columns="position_label", values="median")
        pivot = pivot[[format_position(pos) for pos in POSITION_ORDER]]
        fig, ax = plt.subplots(figsize=(8.6, 2.8))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            vmin=0,
            vmax=1,
            ax=ax,
            cbar_kws={"label": "Corrected frequency"},
        )
        ax.set_xlabel("TIS context position")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "tis_lnm_universal_corrected_frequency_heatmap.png", dpi=300)
        plt.close(fig)

    focal = coefficients.loc[
        (coefficients["scope"] == "universal")
        & (coefficients["quantity"] == "clr_tilt_log2")
        & (
            ((coefficients["position"] == -3) & coefficients["nt"].isin(["A", "G"]))
            | ((coefficients["position"] == 4) & coefficients["nt"].isin(["G", "T"]))
            | ((coefficients["position"] == 5) & (coefficients["nt"] == "C"))
            | ((coefficients["position"] == 6) & (coefficients["nt"] == "G"))
            | ((coefficients["position"] == 7) & (coefficients["nt"] == "G"))
        )
    ].copy()
    if not focal.empty:
        focal["label"] = focal["position_label"] + focal["nt"]
        focal["supported"] = focal["support_90"] != "not_resolved"
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        ax.axvline(0, color="#808080", linestyle="--", linewidth=0.8)
        colors = np.where(focal["supported"], "#1b7837", "#737373")
        ax.errorbar(
            focal["median"],
            focal["label"],
            xerr=[focal["median"] - focal["hdi90_low"], focal["hdi90_high"] - focal["median"]],
            fmt="none",
            ecolor="#595959",
            linewidth=1.2,
        )
        ax.scatter(focal["median"], focal["label"], c=colors, s=34, zorder=3)
        ax.set_xlabel("Universal clr tilt, log2 scale (90% HDI)")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "tis_lnm_universal_focal_tilts_forest.png", dpi=300)
        plt.close(fig)

    neg3 = contrasts.loc[
        (contrasts["contrast"] == "R_minus_Y")
        & (contrasts["quantity"] == "clr_tilt_log2")
        & (contrasts["scope"].isin(["universal", "group_total"]))
        & (contrasts["position"] == -3)
    ].copy()
    if not neg3.empty:
        neg3["label"] = np.where(neg3["scope"] == "universal", "Universal", neg3["group"])
        neg3["supported"] = neg3["support_90"] != "not_resolved"
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.axvline(0, color="#808080", linestyle="--", linewidth=0.8)
        colors = np.where(neg3["supported"], "#1b7837", "#737373")
        ax.errorbar(
            neg3["median"],
            neg3["label"],
            xerr=[neg3["median"] - neg3["hdi90_low"], neg3["hdi90_high"] - neg3["median"]],
            fmt="none",
            ecolor="#595959",
            linewidth=1.2,
        )
        ax.scatter(neg3["median"], neg3["label"], c=colors, s=34, zorder=3)
        ax.set_xlabel("-3 purine contrast, log2 clr tilt (90% HDI)")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "tis_lnm_neg3_purine_forest.png", dpi=300)
        plt.close(fig)


def main() -> None:
    """Run input checks, optional model fitting, posterior summaries, and plots."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(args)]).to_csv(args.output_dir / "tis_lnm_run_config.csv", index=False)

    position_counts = read_position_counts(args.position_counts)
    upstream_bg = read_upstream_background_counts(args.upstream_background_counts)
    sequence_count_path = (
        args.species_metadata if args.species_metadata is not None else args.sequence_counts_tex
    )
    sequence_counts = parse_sequence_counts(sequence_count_path)
    cds_codon_usage = pd.read_csv(args.data_dir / "O_codonCDS.csv", index_col=0)
    cds_backgrounds = coding_phase_backgrounds(cds_codon_usage)
    codon2_position_counts, codon2_validation = reconstruct_codon2_position_counts(
        args.data_dir, sequence_count_path
    )
    species = list(sequence_counts.index)
    validation = build_validation(
        position_counts, upstream_bg, codon2_position_counts, sequence_counts, cds_backgrounds
    )
    model_table = assemble_model_table(
        position_counts, upstream_bg, codon2_position_counts, cds_backgrounds, species
    )
    eq5_validation = validate_eq5(model_table)
    corr, tree_validation, substitutions = read_tree_correlation(species, args.tree, args.tip_map)

    validation.to_csv(args.output_dir / "tis_lnm_validation.csv", index=False)
    eq5_validation.to_csv(args.output_dir / "tis_lnm_eq5_validation.csv", index=False)
    tree_validation.to_csv(args.output_dir / "tis_lnm_tree_validation.csv", index=False)
    substitutions.to_csv(args.output_dir / "tis_lnm_tree_substitutions.csv", index=False)
    codon2_validation.to_csv(args.output_dir / "tis_lnm_codon2_reconstruction_validation.csv")
    model_table.to_csv(args.output_dir / "tis_lnm_input_table.csv", index=False)
    pd.DataFrame(corr, index=species, columns=species).to_csv(
        args.output_dir / "tis_lnm_phylo_correlation_matrix.csv"
    )

    failing = pd.concat([validation, eq5_validation, tree_validation], ignore_index=True)
    failing = failing.loc[failing["status"] == "fail"]
    if not failing.empty:
        raise ValueError(f"Input validation failed: {failing.to_dict('records')}")
    if args.prepare_only:
        print(f"Wrote TIS compositional model inputs to {args.output_dir}")
        return

    idata, diagnostics = fit_model(model_table, corr, args)
    diagnostics.to_csv(args.output_dir / "tis_lnm_diagnostics.csv", index=False)
    groups_present = [group for group in GROUP_ORDER if group in set(model_table["group"])]
    outputs = summarize_site_outputs(idata, model_table, groups_present)
    for name, frame in outputs.items():
        frame.to_csv(args.output_dir / f"tis_lnm_{name}.csv", index=False)
    export_interval_draws(args.output_dir, idata, groups_present)
    write_plots(args.output_dir, outputs)
    if not args.no_save_idata:
        idata.to_netcdf(args.output_dir / "tis_lnm_model.nc")
    print(f"Wrote TIS compositional site model outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
