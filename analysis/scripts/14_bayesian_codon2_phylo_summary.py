#!/usr/bin/env python3
"""Bayesian Pagel-lambda summaries for final compositional codon-2 quantities.

The primary codon-2 model is a compositional Dirichlet-multinomial count model
without phylogenetic covariance in the 61-codon likelihood. This script adds a
separate Bayesian phylogenetic summary layer for cross-species quantities
derived from that final model.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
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

from interval_draws import write_draw_matrix
from tree_utils import apply_tip_map, list_tips, phylogenetic_correlation, read_newick_tree


@dataclass(frozen=True)
class EffectSpec:
    """Description of one codon-2 quantity analyzed with the phylogenetic model."""

    effect: str
    label: str
    plot_label: str
    unit: str
    direction: str | None
    question: str


EFFECT_SPECS = [
    EffectSpec(
        "total_nt_plus_aa",
        "Total nucleotide-site plus amino-acid fit",
        "Total NT+AA fit",
        "weighted log-ratio R2",
        "gt",
        "How much codon-2 structure is captured by nucleotide-site and amino-acid terms together?",
    ),
    EffectSpec(
        "unique_nucleotide_site",
        "Unique nucleotide-site contribution",
        "Unique NT-site contribution",
        "weighted log-ratio R2",
        "gt",
        "Do nucleotide-site terms add cross-species fit after amino-acid terms?",
    ),
    EffectSpec(
        "unique_amino_acid",
        "Unique amino-acid contribution",
        "Unique AA contribution",
        "weighted log-ratio R2",
        "gt",
        "Do amino-acid terms add cross-species fit after nucleotide-site terms?",
    ),
    EffectSpec(
        "shared_overlap",
        "Shared nucleotide-site/amino-acid contribution",
        "Shared NT/AA contribution",
        "weighted log-ratio R2",
        "gt",
        "How much fit is shared by nucleotide-site and amino-acid descriptions?",
    ),
    EffectSpec(
        "unique_amino_acid_minus_nucleotide_site",
        "Unique amino-acid minus nucleotide-site contribution",
        "Unique AA - unique NT",
        "weighted log-ratio R2 difference",
        "gt",
        (
            "Is the unique amino-acid contribution larger than the unique "
            "nucleotide-site contribution?"
        ),
    ),
    EffectSpec(
        "extended_xcg_r2_gain",
        "Extended XCG R2 gain over nucleotide-site plus amino acid",
        "XCG R2 gain",
        "weighted log-ratio R2 difference",
        "gt",
        "Does adding the targeted XCG term improve species-level fit?",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Bayesian Pagel-lambda summaries for compositional codon-2 outputs."
    )
    parser.add_argument("--codon-dir", type=Path, default=Path("results/bayesian_codon2_models"))
    parser.add_argument("--tree", type=Path, default=Path("species_tree.nwk"))
    parser.add_argument("--tip-map", type=Path, default=Path("species_tree_tip_map.csv"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/bayesian_codon2_phylo_summary")
    )
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--tune", type=int, default=1000)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--target-accept", type=float, default=0.99)
    parser.add_argument("--random-seed", type=int, default=260530)
    parser.add_argument("--progressbar", action="store_true")
    parser.add_argument("--save-idata", action="store_true")
    return parser.parse_args()


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def posterior_values(idata: az.InferenceData, var_name: str) -> np.ndarray:
    return idata.posterior[var_name].stack(sample=("chain", "draw")).to_numpy().reshape(-1)


def interval_status(low: float, high: float) -> str:
    if low > 0:
        return "positive"
    if high < 0:
        return "negative"
    return "not_resolved"


def directional_conclusion(low: float, high: float, direction: str | None) -> str:
    status = interval_status(low, high)
    if direction is None:
        return status
    if direction == "gt" and status == "positive":
        return "supported_expected"
    if direction == "lt" and status == "negative":
        return "supported_expected"
    if direction == "gt" and status == "negative":
        return "supported_opposite"
    if direction == "lt" and status == "positive":
        return "supported_opposite"
    return "not_resolved"


def summarize(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    hdi90 = az.hdi(values, hdi_prob=0.90)
    hdi95 = az.hdi(values, hdi_prob=0.95)
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_median": float(np.median(values)),
        f"{prefix}_hdi90_low": float(hdi90[0]),
        f"{prefix}_hdi90_high": float(hdi90[1]),
        f"{prefix}_hdi95_low": float(hdi95[0]),
        f"{prefix}_hdi95_high": float(hdi95[1]),
    }


def read_effects(codon_dir: Path) -> pd.DataFrame:
    """Read per-species codon-2 summaries used as phylogenetic model inputs."""
    common = pd.read_csv(codon_dir / "codon2_comp_species_commonality.csv")
    fit = pd.read_csv(codon_dir / "codon2_comp_species_model_fit.csv")
    common = common.loc[common["quantity"] == "species_commonality_r2"].copy()
    keep_common = [
        "total_nt_plus_aa",
        "unique_nucleotide_site",
        "unique_amino_acid",
        "shared_overlap",
    ]
    common_pivot = common.loc[common["name"].isin(keep_common)].pivot_table(
        index=["Species", "group"],
        columns="name",
        values="median",
        aggfunc="first",
    )
    common_pivot = common_pivot.reset_index()
    missing_common = sorted(set(keep_common).difference(common_pivot.columns))
    if missing_common:
        raise ValueError(f"Missing species commonality quantities: {missing_common}")
    common_pivot["unique_amino_acid_minus_nucleotide_site"] = (
        common_pivot["unique_amino_acid"] - common_pivot["unique_nucleotide_site"]
    )

    fit = fit.loc[fit["quantity"] == "species_weighted_logratio_r2"].copy()
    fit_pivot = fit.pivot_table(
        index=["Species", "group"], columns="model", values="median", aggfunc="first"
    ).reset_index()
    required_fit = {"extended_xcg", "nucleotide_site_plus_amino_acid"}
    missing_fit = sorted(required_fit.difference(fit_pivot.columns))
    if missing_fit:
        raise ValueError(f"Missing species model-fit quantities: {missing_fit}")
    fit_pivot["extended_xcg_r2_gain"] = (
        fit_pivot["extended_xcg"] - fit_pivot["nucleotide_site_plus_amino_acid"]
    )

    effects = common_pivot.merge(
        fit_pivot[["Species", "extended_xcg_r2_gain"]], on="Species", how="left"
    )
    if effects["extended_xcg_r2_gain"].isna().any():
        missing_species = effects.loc[effects["extended_xcg_r2_gain"].isna(), "Species"].tolist()
        raise ValueError(f"Missing XCG species fit gain for: {missing_species}")
    if effects["Species"].duplicated().any():
        dupes = sorted(effects.loc[effects["Species"].duplicated(), "Species"].unique())
        raise ValueError(f"Duplicated species in compositional effects: {dupes}")
    return effects


def read_phylogenetic_correlation(
    effects: pd.DataFrame, tree_path: Path, tip_map_path: Path
) -> tuple[pd.DataFrame, list[str], np.ndarray, pd.DataFrame]:
    """Map species names to tree tips and return the phylogenetic correlation."""
    mapped, substitutions = apply_tip_map(effects, tip_map_path)
    tree = read_newick_tree(tree_path)
    tree_tips = list_tips(tree)
    missing = sorted(set(mapped["tree_tip"]).difference(tree_tips))
    if missing:
        raise ValueError(f"Mapped tips missing from tree: {missing}")
    corr = phylogenetic_correlation(tree, mapped["tree_tip"].tolist())
    return mapped, tree_tips, corr, substitutions


def write_tree_validation(
    output_dir: Path,
    mapped: pd.DataFrame,
    tree_tips: list[str],
    corr: np.ndarray,
    substitutions: pd.DataFrame,
) -> None:
    missing = sorted(set(mapped["tree_tip"]).difference(tree_tips))
    extra = sorted(set(tree_tips).difference(mapped["tree_tip"]))
    eig = np.linalg.eigvalsh((corr + corr.T) / 2.0)
    validation = pd.DataFrame(
        [
            {"check": "n_species", "status": "ok", "detail": str(len(mapped))},
            {"check": "n_tree_tips", "status": "ok", "detail": str(len(tree_tips))},
            {
                "check": "mapped_tips_missing_from_tree",
                "status": "ok" if not missing else "fail",
                "detail": "; ".join(missing),
            },
            {
                "check": "extra_tree_tips",
                "status": "ok" if not extra else "warning",
                "detail": "; ".join(extra),
            },
            {
                "check": "duplicated_mapped_tips",
                "status": "ok" if not mapped["tree_tip"].duplicated().any() else "fail",
                "detail": str(int(mapped["tree_tip"].duplicated().sum())),
            },
            {
                "check": "phylogenetic_correlation_min_eigenvalue",
                "status": "ok" if eig.min() > 0 else "warning",
                "detail": f"{eig.min():.6g}",
            },
            {
                "check": "phylogenetic_correlation_max_eigenvalue",
                "status": "ok",
                "detail": f"{eig.max():.6g}",
            },
            {
                "check": "same_genus_substitutions",
                "status": "ok" if substitutions.empty else "warning",
                "detail": str(len(substitutions)),
            },
        ]
    )
    validation.to_csv(output_dir / "codon2_compositional_phylo_tree_validation.csv", index=False)
    substitutions.to_csv(
        output_dir / "codon2_compositional_phylo_tree_substitutions.csv", index=False
    )


def fit_lambda_model(
    y: np.ndarray, corr: np.ndarray, args: argparse.Namespace, seed: int
) -> tuple[az.InferenceData, dict[str, float]]:
    """Fit the Bayesian Pagel-lambda Gaussian model for one species-level effect."""
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        raise ValueError("Cannot fit non-finite values")
    y_center = float(np.mean(y))
    y_scale = float(np.std(y, ddof=1))
    if not np.isfinite(y_scale) or y_scale <= 1e-12:
        y_scale = 1.0
    z = (y - y_center) / y_scale
    n = len(z)
    ident = np.eye(n)
    with pm.Model(coords={"species": np.arange(n)}) as model:
        lam = pm.Beta("lambda", 1.0, 1.0)
        mu_z = pm.Normal("mu_z", 0.0, 5.0)
        sigma_z = pm.HalfNormal("sigma_z", 2.5)
        c_lambda = lam * corr + (1.0 - lam) * ident
        cov = sigma_z**2 * c_lambda + ident * 1e-6
        pm.MvNormal("observed", mu=pt.ones(n) * mu_z, cov=cov, observed=z, dims="species")
        pm.Deterministic("mu", y_center + y_scale * mu_z)
        pm.Deterministic("sigma", y_scale * sigma_z)
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            cores=args.cores,
            target_accept=args.target_accept,
            random_seed=seed,
            progressbar=args.progressbar,
        )
    diag = az.summary(idata, var_names=["mu", "sigma", "lambda"], kind="diagnostics")
    diagnostics = {
        "max_r_hat": float(diag["r_hat"].max()),
        "min_ess_bulk": float(diag["ess_bulk"].min()),
        "min_ess_tail": float(diag["ess_tail"].min()),
        "divergences": int(idata.sample_stats["diverging"].sum().item()),
    }
    return idata, diagnostics


def summarize_fit(
    idata: az.InferenceData,
    diagnostics: dict[str, float],
    y: np.ndarray,
    spec: EffectSpec,
) -> dict[str, str | float | int]:
    """Summarize one fitted phylogenetic model for tables and figures."""
    mu = posterior_values(idata, "mu")
    sigma = posterior_values(idata, "sigma")
    lam = posterior_values(idata, "lambda")
    mu_summary = summarize(mu, "estimate")
    lambda_summary = summarize(lam, "lambda")
    sigma_summary = summarize(sigma, "sigma")
    low90 = mu_summary["estimate_hdi90_low"]
    high90 = mu_summary["estimate_hdi90_high"]
    return {
        "effect": spec.effect,
        "label": spec.label,
        "plot_label": spec.plot_label,
        "unit": spec.unit,
        "question": spec.question,
        "direction": spec.direction or "",
        "n_species": int(len(y)),
        "observed_mean": float(np.mean(y)),
        "observed_median": float(np.median(y)),
        "observed_sd": float(np.std(y, ddof=1)),
        "observed_min": float(np.min(y)),
        "observed_max": float(np.max(y)),
        "n_species_gt_0": int(np.sum(y > 0)),
        "n_species_lt_0": int(np.sum(y < 0)),
        **mu_summary,
        **lambda_summary,
        **sigma_summary,
        "pr_estimate_gt0": float(np.mean(mu > 0)),
        "pr_estimate_lt0": float(np.mean(mu < 0)),
        "support_90": interval_status(low90, high90),
        "conclusion_90": directional_conclusion(low90, high90, spec.direction),
        **diagnostics,
    }


def write_plots(output_dir: Path, summary: pd.DataFrame) -> None:
    """Write forest and lambda plots for the phylogenetic summaries."""
    sns.set_theme(style="whitegrid")
    ordered = summary.copy()
    ordered["plot_label"] = pd.Categorical(
        ordered["plot_label"],
        categories=list(reversed(ordered["plot_label"].tolist())),
        ordered=True,
    )
    color_map = {
        "supported_expected": "#1b7837",
        "supported_opposite": "#b2182b",
        "not_resolved": "#737373",
        "positive": "#1b7837",
        "negative": "#b2182b",
    }
    colors = [color_map.get(value, "#737373") for value in ordered["conclusion_90"]]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axvline(0, color="#999999", linestyle="--", linewidth=0.8)
    ax.errorbar(
        ordered["estimate_median"],
        ordered["plot_label"],
        xerr=[
            ordered["estimate_median"] - ordered["estimate_hdi90_low"],
            ordered["estimate_hdi90_high"] - ordered["estimate_median"],
        ],
        fmt="none",
        ecolor="#555555",
        linewidth=1.1,
        capsize=2.5,
    )
    ax.scatter(ordered["estimate_median"], ordered["plot_label"], c=colors, s=34, zorder=3)
    ax.set_xlabel("Phylogenetic mean, posterior median and 90% HDI")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "codon2_compositional_phylo_effect_forest.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.errorbar(
        ordered["lambda_median"],
        ordered["plot_label"],
        xerr=[
            ordered["lambda_median"] - ordered["lambda_hdi90_low"],
            ordered["lambda_hdi90_high"] - ordered["lambda_median"],
        ],
        fmt="o",
        color="#2b6cb0",
        ecolor="#555555",
        linewidth=1.0,
        capsize=2.5,
    )
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Pagel's lambda, posterior median and 90% HDI")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(output_dir / "codon2_compositional_phylo_lambda_plot.png", dpi=300)
    plt.close(fig)


def main() -> None:
    """Run all codon-2 phylogenetic summaries and write tables and figures."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "codon_dir": str(args.codon_dir),
                "tree": str(args.tree),
                "tip_map": str(args.tip_map),
                "draws": args.draws,
                "tune": args.tune,
                "chains": args.chains,
                "cores": args.cores,
                "target_accept": args.target_accept,
                "random_seed": args.random_seed,
                "save_idata": args.save_idata,
            }
        ]
    ).to_csv(args.output_dir / "codon2_compositional_phylo_run_config.csv", index=False)

    effects = read_effects(args.codon_dir)
    effects.to_csv(args.output_dir / "codon2_compositional_phylo_input_effects.csv", index=False)
    mapped, tree_tips, corr, substitutions = read_phylogenetic_correlation(
        effects, args.tree, args.tip_map
    )
    write_tree_validation(args.output_dir, mapped, tree_tips, corr, substitutions)
    pd.DataFrame(corr, index=mapped["Species"], columns=mapped["Species"]).to_csv(
        args.output_dir / "codon2_compositional_phylo_correlation_matrix.csv"
    )

    summary_rows = []
    diagnostic_rows = []
    mu_draws_by_label: dict[str, np.ndarray] = {}
    for idx, spec in enumerate(EFFECT_SPECS):
        if spec.effect not in mapped.columns:
            raise ValueError(f"Missing effect column: {spec.effect}")
        y = mapped[spec.effect].to_numpy(float)
        idata, diagnostics = fit_lambda_model(y, corr, args, args.random_seed + idx)
        summary_rows.append(summarize_fit(idata, diagnostics, y, spec))
        diagnostic_rows.append({"effect": spec.effect, **diagnostics})
        mu_draws_by_label[spec.plot_label] = posterior_values(idata, "mu")
        if args.save_idata:
            idata.to_netcdf(
                args.output_dir / f"codon2_compositional_phylo_{safe_name(spec.effect)}.nc"
            )

    summary = pd.DataFrame(summary_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)
    ordered_summary = summary.sort_values("estimate_median")
    write_draw_matrix(
        args.output_dir / "mcmc_interval_draws" / "codon2_phylo_effect_draws.csv",
        {row.plot_label: mu_draws_by_label[row.plot_label] for row in ordered_summary.itertuples()},
    )
    summary.to_csv(args.output_dir / "codon2_compositional_phylo_effect_summary.csv", index=False)
    diagnostics.to_csv(args.output_dir / "codon2_compositional_phylo_diagnostics.csv", index=False)
    write_plots(args.output_dir, summary)
    print(f"Wrote compositional codon-2 phylogenetic summaries to {args.output_dir}")


if __name__ == "__main__":
    main()
