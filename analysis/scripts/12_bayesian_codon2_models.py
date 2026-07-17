#!/usr/bin/env python3
"""Eq. 5-consistent Bayesian codon-2 Dirichlet-multinomial models.

The codon baseline is the product of species-specific CDS nucleotide
backgrounds at codon positions 1/2/3, normalized over sense codons.  This makes
the codon model an extension of the paper's compositional site correction.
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
import seaborn as sns

from codon_features import (
    AA_LEVELS,
    GROUP_ORDER,
    NT_LEVELS,
    SPECIES_GROUPS,
    codon_feature_table,
    parse_sequence_counts,
    read_probability_inputs,
    reconstruct_codon_counts,
)
from codon2_bayesian_model_core import (
    MODEL_SPECS,
    fit_model,
    phase_product_baseline,
    posterior_array,
    summarize,
    summarize_coefficients,
    summarize_commonality,
    summarize_model_comparison,
    validate_phase_baseline,
)
from interval_draws import write_draw_matrix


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
    parser = argparse.ArgumentParser(description="Run Eq. 5-consistent codon-2 Bayesian DM models.")
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--species-metadata",
        type=Path,
        default=None,
        help="Processed CSV/TSV with species and TIS sequence counts.",
    )
    parser.add_argument("--sequence-counts-tex", type=Path, default=Path("elsarticle-main.tex"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/bayesian_codon2_models"))
    parser.add_argument("--models", default=DEFAULT_MODELS)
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
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--no-save-idata", action="store_true")
    return parser.parse_args()


def write_plots(
    output_dir: Path,
    model_comparison: pd.DataFrame,
    commonality: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> None:
    """Write the component plots made directly from codon-2 summaries."""
    sns.set_theme(style="whitegrid")
    r2 = model_comparison.loc[model_comparison["quantity"] == "weighted_logratio_r2"].copy()
    if not r2.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        order = list(r2["model"])
        ax.errorbar(
            np.arange(len(r2)),
            r2["median"],
            yerr=[r2["median"] - r2["hdi90_low"], r2["hdi90_high"] - r2["median"]],
            fmt="o",
            color="#2b6cb0",
            ecolor="#595959",
        )
        ax.set_xticks(np.arange(len(r2)), order, rotation=20, ha="right")
        ax.set_ylabel("Weighted log-ratio R2 (90% HDI)")
        ax.set_xlabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "codon2_compositional_model_r2_plot.png", dpi=300)
        plt.close(fig)
    if not commonality.empty:
        common = commonality.loc[
            (commonality["component"] == "commonality_r2")
            & (commonality["name"] != "total_nt_plus_aa")
        ].copy()
        fig, ax = plt.subplots(figsize=(6.8, 3.8))
        ax.barh(common["label"], common["median"], color="#4c78a8")
        for y, (_, row) in enumerate(common.iterrows()):
            ax.plot([row["hdi90_low"], row["hdi90_high"]], [y, y], color="black", linewidth=1.3)
        ax.set_xlabel("Improvement in weighted log-ratio R2 (90% HDI)")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "codon2_compositional_commonality_plot.png", dpi=300)
        plt.close(fig)
    if coefficients.empty or "scope" not in coefficients.columns:
        return
    focal = coefficients.loc[
        (coefficients["scope"] == "universal")
        & (
            (
                (coefficients["component"] == "nucleotide_site")
                & coefficients["label"].isin(["+4G", "+4T", "+5C", "+6G"])
            )
            | ((coefficients["component"] == "contrast") & (coefficients["variable"] == "nme"))
            | ((coefficients["component"] == "specific") & (coefficients["variable"] == "xcg"))
        )
    ].copy()
    if not focal.empty:
        focal["supported"] = focal["support_90"] != "not_resolved"
        fig, ax = plt.subplots(figsize=(7.0, max(3.2, 0.35 * len(focal))))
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
        ax.set_xlabel("Universal effect, log scale (90% HDI)")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(output_dir / "codon2_compositional_focal_forest.png", dpi=300)
        plt.close(fig)


def export_interval_draws(
    output_dir: Path, idata: az.InferenceData, coefficients: pd.DataFrame
) -> None:
    """Write posterior draw matrices for codon-2 bayesplot interval figures."""
    draw_dir = output_dir / "mcmc_interval_draws"
    display_nts = ["A", "T", "G", "C"]
    nt_columns: dict[str, np.ndarray] = {}
    for var_name, position in [("n4", "+4"), ("n5", "+5"), ("n6", "+6")]:
        draws = posterior_array(idata, f"{var_name}_universal")
        nt_index = {nt: idx for idx, nt in enumerate(NT_LEVELS)}
        for nt in display_nts:
            nt_columns[f"{position}{nt}"] = draws[:, nt_index[nt]]
    write_draw_matrix(draw_dir / "codon2_nucleotide_effects_draws.csv", nt_columns)

    aa_summary = coefficients.loc[
        (coefficients["scope"] == "universal") & (coefficients["component"] == "amino_acid")
    ].copy()
    aa_summary = aa_summary.sort_values("median")
    aa_draws = posterior_array(idata, "aa_universal")
    aa_index = {aa: idx for idx, aa in enumerate(AA_LEVELS)}
    write_draw_matrix(
        draw_dir / "codon2_amino_acid_effects_draws.csv",
        {aa: aa_draws[:, aa_index[aa]] for aa in aa_summary["label"] if aa in aa_index},
    )


def main() -> None:
    """Prepare codon-2 inputs, fit nested models, and write summaries and plots."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([vars(args)]).to_csv(args.output_dir / "codon2_comp_run_config.csv", index=False)
    observed, _old_baseline = read_probability_inputs(args.data_dir)
    sequence_count_path = (
        args.species_metadata if args.species_metadata is not None else args.sequence_counts_tex
    )
    sequence_counts = parse_sequence_counts(sequence_count_path)
    counts, validation = reconstruct_codon_counts(observed, sequence_counts)
    cds_codon_usage = pd.read_csv(args.data_dir / "O_codonCDS.csv", index_col=0)
    baseline, phase_background = phase_product_baseline(
        cds_codon_usage.loc[observed.index], list(observed.columns)
    )
    baseline_validation = validate_phase_baseline(observed, baseline)
    features = codon_feature_table(list(observed.columns))
    groups = pd.Series(
        {species: SPECIES_GROUPS[species] for species in observed.index}, name="group"
    )
    counts.to_csv(args.output_dir / "codon2_comp_reconstructed_counts.csv")
    validation.to_csv(args.output_dir / "codon2_comp_count_validation.csv")
    baseline.to_csv(args.output_dir / "codon2_comp_phase_product_baseline.csv")
    phase_background.to_csv(args.output_dir / "codon2_comp_phase_backgrounds.csv", index=False)
    baseline_validation.to_csv(args.output_dir / "codon2_comp_baseline_validation.csv", index=False)
    features.to_csv(args.output_dir / "codon2_comp_codon_features.csv", index=False)
    if (baseline_validation["status"] == "fail").any():
        raise ValueError(f"Baseline validation failed: {baseline_validation.to_dict('records')}")
    if args.prepare_only:
        print(f"Wrote codon-2 compositional model inputs to {args.output_dir}")
        return
    selected = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown = sorted(set(selected).difference(MODEL_SPECS))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")
    metrics_by_model: dict[str, dict[str, np.ndarray]] = {}
    diagnostics_rows = []
    species_fit_rows = []
    last_idata: az.InferenceData | None = None
    for offset, name in enumerate(selected):
        print(
            f"Fitting codon-2 compositional DM model {name} ({offset + 1}/{len(selected)})",
            flush=True,
        )
        idata, metrics, diagnostics, species_fit = fit_model(
            MODEL_SPECS[name],
            counts,
            baseline,
            features,
            groups.loc[observed.index],
            args,
            args.random_seed + offset,
        )
        divergences = int(diagnostics["divergences"].sum())
        print(
            f"Finished {name}: max R-hat={diagnostics['max_r_hat'].max():.3f}, "
            f"divergences={divergences}",
            flush=True,
        )
        metrics_by_model[name] = metrics
        diagnostics_rows.append(diagnostics)
        species_fit_rows.append(species_fit)
        if not args.no_save_idata:
            idata.to_netcdf(args.output_dir / f"codon2_comp_{name}.nc")
        if (
            name == "extended_xcg"
            or MODEL_SPECS[name].include_nt
            or MODEL_SPECS[name].include_aa
            or MODEL_SPECS[name].include_xcg
            or last_idata is None
        ):
            last_idata = idata
    diagnostics = pd.concat(diagnostics_rows, ignore_index=True)
    diagnostics.to_csv(args.output_dir / "codon2_comp_diagnostics.csv", index=False)
    species_fit = pd.concat(species_fit_rows, ignore_index=True)
    species_fit.to_csv(args.output_dir / "codon2_comp_species_model_fit.csv", index=False)
    model_comparison = summarize_model_comparison(metrics_by_model)
    model_comparison.to_csv(args.output_dir / "codon2_comp_model_comparison.csv", index=False)
    commonality, species_commonality_samples = summarize_commonality(metrics_by_model)
    commonality.to_csv(args.output_dir / "codon2_comp_commonality.csv", index=False)
    if not species_commonality_samples.empty:
        species_names = list(counts.index)
        species_rows = []
        for _, row in species_commonality_samples.iterrows():
            species_name = species_names[int(row["species_idx"])]
            species_rows.append(
                summarize(
                    row["samples"],
                    Species=species_name,
                    group=groups.loc[species_name],
                    name=row["name"],
                    quantity="species_commonality_r2",
                )
            )
        pd.DataFrame(species_rows).to_csv(
            args.output_dir / "codon2_comp_species_commonality.csv", index=False
        )
    if last_idata is not None:
        groups_present = [group for group in GROUP_ORDER if group in set(groups)]
        coefficients, group_contrasts = summarize_coefficients(last_idata, groups_present)
        coefficients.to_csv(args.output_dir / "codon2_comp_coefficients.csv", index=False)
        group_contrasts.to_csv(args.output_dir / "codon2_comp_group_contrasts.csv", index=False)
        export_interval_draws(args.output_dir, last_idata, coefficients)
        write_plots(args.output_dir, model_comparison, commonality, coefficients)
    print(f"Wrote codon-2 compositional codon model outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
