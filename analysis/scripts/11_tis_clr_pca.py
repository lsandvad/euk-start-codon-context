#!/usr/bin/env python3
"""Compositional clr-PCA for background-corrected TIS contexts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_CACHE_ROOT = Path.cwd() / "results"
DEFAULT_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_CACHE_ROOT / "mpl_cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(DEFAULT_CACHE_ROOT / "xdg_cache"))

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 9,
    }
)


POSITIONS = [-7, -6, -5, -4, -3, -2, -1, 4, 5, 6, 7]
NTS = ["A", "T", "G", "C"]
GROUP_ORDER = [
    "Vertebrates",
    "Other animals",
    "Fungi",
    "Monocots",
    "Dicots",
    "Lycophyte",
    "Protists/other",
]
GROUP_DISPLAY_LABELS = {
    "Vertebrates": "Vertebrates",
    "Other animals": "Invertebrates",
    "Fungi": "Fungi",
    "Monocots": "Monocots",
    "Dicots": "Dicots",
    "Lycophyte": "Lycophyte",
    "Protists/other": "Protists",
}
GROUP_COLORS = {
    "Vertebrates": "#d95f8d",
    "Other animals": "#66a61e",
    "Fungi": "#d73027",
    "Monocots": "#1f9bcf",
    "Dicots": "#253494",
    "Lycophyte": "#41b6c4",
    "Protists/other": "#f28e2b",
}
MANUSCRIPT_GROUP_LABEL_POSITIONS = {
    "Vertebrates": (-1.00, 1.50),
    "Other animals": (-0.95, 0.70),
    "Fungi": (-2.00, 0.50),
    "Monocots": (1.25, 0.35),
    "Dicots": (0.50, -0.20),
    "Lycophyte": (1.20, -0.20),
    "Protists/other": (-0.20, 2.25),
}
VERTEBRATE_CONNECTOR_END = (-0.10, 0.20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run clr-PCA on Eq. 5 corrected TIS context compositions."
    )
    parser.add_argument(
        "--input-table",
        type=Path,
        default=Path("results/bayesian_tis_position_model/tis_lnm_input_table.csv"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/tis_clr_pca"))
    parser.add_argument("--n-labels", type=int, default=8)
    parser.add_argument("--n-biplot-loadings", type=int, default=10)
    parser.add_argument("--label-groups", action="store_true")
    return parser.parse_args()


def format_position(position: int) -> str:
    return f"+{position}" if position > 0 else str(position)


def pretty_species(species: str) -> str:
    return species.replace("_", " ")


def display_group(group: str) -> str:
    return GROUP_DISPLAY_LABELS.get(str(group), str(group))


def style_pca_axes(ax: plt.Axes) -> None:
    """Apply the open-axis style used by the manuscript PCA figures."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def closure(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values / values.sum(axis=axis, keepdims=True)


def clr(comp: np.ndarray) -> np.ndarray:
    comp = np.asarray(comp, dtype=float)
    log_comp = np.log(comp)
    return log_comp - log_comp.mean(axis=-1, keepdims=True)


def confidence_ellipse(points: np.ndarray, ax: plt.Axes, color: str) -> None:
    if points.shape[0] < 3:
        return
    center = points.mean(axis=0)
    cov = np.cov(points, rowvar=False)
    if not np.isfinite(cov).all() or np.linalg.matrix_rank(cov) < 2:
        return
    values, vectors = np.linalg.eigh(cov)
    order = values.argsort()[::-1]
    values = values[order]
    vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    rotated = (points - center) @ vectors
    scaled_distance = np.sqrt(np.sum((rotated / np.sqrt(values)) ** 2, axis=1))
    # Keep the manuscript-style ellipse, but expand it enough to cover the
    # displayed points in groups with long tails such as fungi.
    scale = max(1.794, float(np.max(scaled_distance)) * 1.08)
    width, height = 2 * scale * np.sqrt(values)
    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        facecolor=color,
        edgecolor=color,
        alpha=0.12,
        linewidth=1.0,
    )
    ax.add_patch(ellipse)


def annotate_group_labels(scores: pd.DataFrame, ax: plt.Axes, pc_y: str) -> None:
    """Place group labels at the manuscript positions on the PC1/PC2 plot."""
    for group in GROUP_ORDER:
        sub = scores.loc[scores["group"] == group]
        if sub.empty:
            continue
        if pc_y == "PC2" and group in MANUSCRIPT_GROUP_LABEL_POSITIONS:
            label_x, label_y = MANUSCRIPT_GROUP_LABEL_POSITIONS[group]
        else:
            label_x = float(sub["PC1"].mean())
            label_y = float(sub[pc_y].mean())
        ax.text(
            label_x,
            label_y,
            display_group(group),
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=GROUP_COLORS[group],
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": "white",
                "edgecolor": GROUP_COLORS[group],
                "alpha": 0.88,
                "linewidth": 0.8,
            },
            zorder=5,
        )
    if pc_y == "PC2" and "Vertebrates" in set(scores["group"]):
        label_x, label_y = MANUSCRIPT_GROUP_LABEL_POSITIONS["Vertebrates"]
        end_x, end_y = VERTEBRATE_CONNECTOR_END
        ax.plot(
            [label_x, end_x],
            [label_y - 0.08, end_y],
            color=GROUP_COLORS["Vertebrates"],
            linewidth=0.5,
            alpha=0.85,
            zorder=4,
        )


def orient_pca_to_manuscript(
    scores: pd.DataFrame, loadings: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fix arbitrary PCA signs to the orientation used in the manuscript."""
    oriented_scores = scores.copy()
    oriented_loadings = loadings.copy()

    pc1_anchor = oriented_loadings.loc[
        (oriented_loadings["pc"] == "PC1")
        & (oriented_loadings["position"] == -3)
        & (oriented_loadings["nt"] == "A"),
        "loading",
    ].iloc[0]
    if pc1_anchor > 0:
        oriented_scores["PC1"] *= -1
        oriented_loadings.loc[oriented_loadings["pc"] == "PC1", "loading"] *= -1

    pc2_anchor = oriented_loadings.loc[
        (oriented_loadings["pc"] == "PC2")
        & (oriented_loadings["position"] == -3)
        & (oriented_loadings["nt"] == "T"),
        "loading",
    ].iloc[0]
    if pc2_anchor > 0:
        oriented_scores["PC2"] *= -1
        oriented_loadings.loc[oriented_loadings["pc"] == "PC2", "loading"] *= -1

    protist_pc3 = oriented_scores.loc[
        oriented_scores["group"] == "Protists/other", "PC3"
    ].mean()
    if protist_pc3 < 0:
        oriented_scores["PC3"] *= -1
        oriented_loadings.loc[oriented_loadings["pc"] == "PC3", "loading"] *= -1

    return oriented_scores, oriented_loadings


def build_corrected_table(input_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create background-corrected compositions and validation checks for PCA."""
    table = input_table.copy()
    required = {
        "species",
        "position",
        "group",
        "A_count",
        "T_count",
        "G_count",
        "C_count",
        "N",
        "b_A",
        "b_T",
        "b_G",
        "b_C",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f"Input table missing columns: {missing}")
    table = table.loc[table["position"].isin(POSITIONS)].copy()
    table["position"] = table["position"].astype(int)
    table["position_label"] = table["position"].map(format_position)
    table = table.sort_values(["species", "position"]).reset_index(drop=True)

    observed = table[[f"{nt}_count" for nt in NTS]].to_numpy(float) / table[["N"]].to_numpy(float)
    background = table[[f"b_{nt}" for nt in NTS]].to_numpy(float)
    corrected = closure(observed / background, axis=1)
    corrected_clr = clr(corrected)

    rows = []
    for row_idx, row in table.iterrows():
        for nt_idx, nt in enumerate(NTS):
            rows.append(
                {
                    "species": row["species"],
                    "species_label": pretty_species(row["species"]),
                    "group": row["group"],
                    "position": int(row["position"]),
                    "position_label": row["position_label"],
                    "nt": nt,
                    "observed_frequency": observed[row_idx, nt_idx],
                    "background_frequency": background[row_idx, nt_idx],
                    "corrected_frequency": corrected[row_idx, nt_idx],
                    "clr": corrected_clr[row_idx, nt_idx],
                }
            )
    corrected_table = pd.DataFrame(rows)

    validation_rows = []
    species = sorted(table["species"].unique())
    species_position_counts = table.groupby("species")["position"].nunique()
    validation_rows.append(
        {
            "check": "n_species",
            "status": "ok" if len(species) == 60 else "warning",
            "detail": str(len(species)),
        }
    )
    validation_rows.append(
        {
            "check": "all_species_have_11_positions",
            "status": "ok" if (species_position_counts == len(POSITIONS)).all() else "fail",
            "detail": str(species_position_counts.to_dict()),
        }
    )
    validation_rows.append(
        {
            "check": "no_duplicate_species_positions",
            "status": "ok" if not table.duplicated(["species", "position"]).any() else "fail",
            "detail": str(int(table.duplicated(["species", "position"]).sum())),
        }
    )
    validation_rows.append(
        {
            "check": "observed_frequencies_positive",
            "status": "ok" if observed.min() > 0 else "fail",
            "detail": f"min={observed.min():.6g}",
        }
    )
    validation_rows.append(
        {
            "check": "background_frequencies_positive",
            "status": "ok" if background.min() > 0 else "fail",
            "detail": f"min={background.min():.6g}",
        }
    )
    validation_rows.append(
        {
            "check": "corrected_frequencies_sum_to_one",
            "status": "ok" if np.max(np.abs(corrected.sum(axis=1) - 1)) < 1e-12 else "fail",
            "detail": f"max_abs_error={np.max(np.abs(corrected.sum(axis=1) - 1)):.6g}",
        }
    )
    validation_rows.append(
        {
            "check": "clr_sums_to_zero_by_position",
            "status": "ok" if np.max(np.abs(corrected_clr.sum(axis=1))) < 1e-12 else "fail",
            "detail": f"max_abs_error={np.max(np.abs(corrected_clr.sum(axis=1))):.6g}",
        }
    )
    return corrected_table, pd.DataFrame(validation_rows)


def run_pca(
    corrected_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run clr-PCA and return species scores, loadings, variance, and checks."""
    species_meta = (
        corrected_table[["species", "species_label", "group"]]
        .drop_duplicates()
        .sort_values("species")
        .reset_index(drop=True)
    )
    feature_cols = []
    matrix_cols = []
    for position in POSITIONS:
        for nt in NTS:
            values = corrected_table.loc[
                (corrected_table["position"] == position) & (corrected_table["nt"] == nt),
                ["species", "clr"],
            ]
            values = values.set_index("species").loc[species_meta["species"], "clr"].to_numpy(float)
            matrix_cols.append(values)
            feature_cols.append(
                (position, format_position(position), nt, f"{format_position(position)}:{nt}")
            )
    x = np.column_stack(matrix_cols)
    centered = x - x.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    scores = u * s
    eigenvalues = (s**2) / (centered.shape[0] - 1)
    variance_ratio = eigenvalues / eigenvalues.sum()

    score_rows = species_meta.copy()
    for idx in range(min(10, scores.shape[1])):
        score_rows[f"PC{idx + 1}"] = scores[:, idx]
    score_rows["pc1_pc2_distance"] = np.sqrt(score_rows["PC1"] ** 2 + score_rows["PC2"] ** 2)
    score_rows["outlier_rank_pc1_pc2"] = (
        score_rows["pc1_pc2_distance"].rank(method="first", ascending=False).astype(int)
    )
    score_rows["label_in_pc1_pc2"] = score_rows["outlier_rank_pc1_pc2"] <= 8

    loading_rows = []
    for feature_idx, (position, position_label, nt, feature) in enumerate(feature_cols):
        for pc_idx in range(min(10, vt.shape[0])):
            loading = vt[pc_idx, feature_idx]
            loading_rows.append(
                {
                    "feature": feature,
                    "position": position,
                    "position_label": position_label,
                    "nt": nt,
                    "pc": f"PC{pc_idx + 1}",
                    "loading": loading,
                    "abs_loading": abs(loading),
                    "contribution": loading**2,
                }
            )
    loadings = pd.DataFrame(loading_rows)
    variance = pd.DataFrame(
        {
            "pc": [f"PC{i + 1}" for i in range(len(eigenvalues))],
            "eigenvalue": eigenvalues,
            "variance_ratio": variance_ratio,
            "variance_percent": variance_ratio * 100,
            "cumulative_variance_percent": np.cumsum(variance_ratio) * 100,
        }
    )

    euclidean = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    rss = np.zeros_like(euclidean)
    for position in POSITIONS:
        pos_cols = [idx for idx, feature in enumerate(feature_cols) if feature[0] == position]
        rss += ((x[:, None, pos_cols] - x[None, :, pos_cols]) ** 2).sum(axis=2)
    rss = np.sqrt(rss)
    distance_check = pd.DataFrame(
        [
            {
                "check": "stacked_clr_euclidean_matches_rss_aitchison",
                "status": "ok" if np.max(np.abs(euclidean - rss)) < 1e-12 else "fail",
                "detail": f"max_abs_error={np.max(np.abs(euclidean - rss)):.6g}",
            },
            {
                "check": "pca_scores_centered",
                "status": "ok" if np.max(np.abs(scores.mean(axis=0))) < 1e-12 else "fail",
                "detail": f"max_abs_mean={np.max(np.abs(scores.mean(axis=0))):.6g}",
            },
        ]
    )
    return score_rows, loadings, variance, distance_check


def plot_scores(
    scores: pd.DataFrame,
    variance: pd.DataFrame,
    output_dir: Path,
    pc_y: str = "PC2",
    label_groups: bool = False,
) -> None:
    """Plot species scores for PC1 against the requested second component."""
    pcx = "PC1"
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for group in GROUP_ORDER:
        sub = scores.loc[scores["group"] == group]
        if sub.empty:
            continue
        color = GROUP_COLORS[group]
        ax.scatter(
            sub[pcx],
            sub[pc_y],
            label=display_group(group),
            color=color,
            s=42,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        if len(sub) >= 3:
            confidence_ellipse(sub[[pcx, pc_y]].to_numpy(float), ax, color)
    for _, row in scores.loc[
        scores["label_in_pc1_pc2"] if pc_y == "PC2" else scores["outlier_rank_pc1_pc2"] <= 0
    ].iterrows():
        ax.annotate(
            row["species_label"],
            (row[pcx], row[pc_y]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
        )
    ax.axhline(0, color="#9e9e9e", linewidth=0.8)
    ax.axvline(0, color="#9e9e9e", linewidth=0.8)
    style_pca_axes(ax)
    vx = variance.loc[variance["pc"] == pcx, "variance_percent"].iloc[0]
    vy = variance.loc[variance["pc"] == pc_y, "variance_percent"].iloc[0]
    ax.set_xlabel(f"{pcx} ({vx:.1f}% variance)")
    ax.set_ylabel(f"{pc_y} ({vy:.1f}% variance)")
    if label_groups and pc_y == "PC2":
        annotate_group_labels(scores, ax, pc_y)
    else:
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    suffix = "pc1_pc2" if pc_y == "PC2" else "pc1_pc3"
    fig.savefig(output_dir / f"tis_context_clr_pca_{suffix}.png", dpi=300)
    plt.close(fig)


def plot_loadings(loadings: pd.DataFrame, output_dir: Path) -> None:
    """Write the PC1/PC2 loading heatmap used in the supplement."""
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True, constrained_layout=True)
    vmax = loadings.loc[loadings["pc"].isin(["PC1", "PC2"]), "loading"].abs().max()
    for ax, pc in zip(axes, ["PC1", "PC2"]):
        mat = (
            loadings.loc[loadings["pc"] == pc]
            .pivot(index="nt", columns="position_label", values="loading")
            .loc[NTS, [format_position(p) for p in POSITIONS]]
        )
        image = ax.imshow(mat.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_yticks(range(len(NTS)))
        ax.set_yticklabels(NTS)
        for y in range(mat.shape[0]):
            for x_idx in range(mat.shape[1]):
                ax.text(x_idx, y, f"{mat.iloc[y, x_idx]:.2f}", ha="center", va="center", fontsize=6)
    axes[-1].set_xticks(range(len(POSITIONS)))
    axes[-1].set_xticklabels([format_position(p) for p in POSITIONS])
    fig.colorbar(image, ax=axes, shrink=0.85, label="PCA loading")
    fig.savefig(output_dir / "tis_context_clr_pca_loadings_heatmap.png", dpi=300)
    plt.close(fig)


def plot_biplot(
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    variance: pd.DataFrame,
    output_dir: Path,
    n_loadings: int,
    label_groups: bool = False,
) -> None:
    """Write the PC1/PC2 biplot with the strongest loading arrows."""
    loading_wide = (
        loadings.loc[loadings["pc"].isin(["PC1", "PC2"])]
        .pivot_table(
            index=["feature", "position_label", "nt"],
            columns="pc",
            values="loading",
            aggfunc="first",
        )
        .reset_index()
    )
    loading_wide["pc1_pc2_norm"] = np.sqrt(loading_wide["PC1"] ** 2 + loading_wide["PC2"] ** 2)
    top = loading_wide.sort_values("pc1_pc2_norm", ascending=False).head(n_loadings).copy()

    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    for group in GROUP_ORDER:
        sub = scores.loc[scores["group"] == group]
        if sub.empty:
            continue
        color = GROUP_COLORS[group]
        ax.scatter(
            sub["PC1"],
            sub["PC2"],
            label=display_group(group),
            color=color,
            s=38,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        if len(sub) >= 3:
            confidence_ellipse(sub[["PC1", "PC2"]].to_numpy(float), ax, color)
    x_half_range = max(abs(scores["PC1"].min()), abs(scores["PC1"].max()))
    y_half_range = max(abs(scores["PC2"].min()), abs(scores["PC2"].max()))
    loading_norm = top["pc1_pc2_norm"].max()
    arrow_scale = 0.72 * min(x_half_range, y_half_range) / loading_norm if loading_norm > 0 else 1.0
    for _, row in top.iterrows():
        x = row["PC1"] * arrow_scale
        y = row["PC2"] * arrow_scale
        arrow = FancyArrowPatch(
            (0, 0),
            (x, y),
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=0.55,
            color="#222222",
            alpha=0.78,
            zorder=4,
            shrinkA=0,
            shrinkB=0,
        )
        ax.add_patch(arrow)
        ax.annotate(
            f"{row['position_label']}{row['nt']}",
            (x, y),
            xytext=(4 if x >= 0 else -4, 4 if y >= 0 else -8),
            textcoords="offset points",
            ha="left" if x >= 0 else "right",
            fontsize=8,
            color="#222222",
        )

    ax.axhline(0, color="#9e9e9e", linewidth=0.8)
    ax.axvline(0, color="#9e9e9e", linewidth=0.8)
    style_pca_axes(ax)
    pc1 = variance.loc[variance["pc"] == "PC1", "variance_percent"].iloc[0]
    pc2 = variance.loc[variance["pc"] == "PC2", "variance_percent"].iloc[0]
    ax.set_xlabel(f"PC1 ({pc1:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pc2:.1f}% variance)")
    if label_groups:
        annotate_group_labels(scores, ax, "PC2")
    else:
        ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_xlim(-2.15, 1.25)
    ax.set_ylim(-2.25, 2.35)
    fig.tight_layout()
    fig.savefig(output_dir / "tis_context_clr_pca_biplot_pc1_pc2.png", dpi=300)
    plt.close(fig)


def main() -> None:
    """Build corrected contexts, run PCA, and write PCA tables and figures."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_table = pd.read_csv(args.input_table)
    corrected_table, validation = build_corrected_table(input_table)
    scores, loadings, variance, distance_check = run_pca(corrected_table)
    scores, loadings = orient_pca_to_manuscript(scores, loadings)
    scores["label_in_pc1_pc2"] = scores["outlier_rank_pc1_pc2"] <= args.n_labels
    validation = pd.concat([validation, distance_check], ignore_index=True)

    corrected_table.to_csv(
        args.output_dir / "tis_context_clr_pca_corrected_frequencies.csv", index=False
    )
    scores.to_csv(args.output_dir / "tis_context_clr_pca_scores.csv", index=False)
    loadings.to_csv(args.output_dir / "tis_context_clr_pca_loadings.csv", index=False)
    variance.to_csv(args.output_dir / "tis_context_clr_pca_variance.csv", index=False)
    validation.to_csv(args.output_dir / "tis_context_clr_pca_validation.csv", index=False)
    plot_scores(scores, variance, args.output_dir, "PC2", label_groups=args.label_groups)
    plot_scores(scores, variance, args.output_dir, "PC3", label_groups=False)
    plot_biplot(
        scores,
        loadings,
        variance,
        args.output_dir,
        args.n_biplot_loadings,
        label_groups=args.label_groups,
    )
    plot_loadings(loadings, args.output_dir)
    print(f"Wrote clr-PCA outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
