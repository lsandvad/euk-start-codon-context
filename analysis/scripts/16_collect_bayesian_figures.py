#!/usr/bin/env python3
"""Collect manuscript-facing figures from generated component plots."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]


DIRECT_FIGURES = [
    (
        "tis_clr_pca_biplot.png",
        "tis_pca/tis_context_clr_pca_biplot_pc1_pc2.png",
        "main clr-PCA biplot",
    ),
    (
        "suppl_pca_pc1_pc3.png",
        "tis_pca/tis_context_clr_pca_pc1_pc3.png",
        "supplementary PC1/PC3 clr-PCA",
    ),
    (
        "suppl_pca_loadings_heatmap.png",
        "tis_pca/tis_context_clr_pca_loadings_heatmap.png",
        "supplementary PCA loadings",
    ),
    (
        "tis_neg3_purine_contrast.png",
        "figure_components/tis_neg3_purine_contrast.png",
        "TIS -3 purine contrast",
    ),
    (
        "tis_focal_universal_effects.png",
        "figure_components/tis_focal_universal_effects.png",
        "focal TIS universal effects",
    ),
    (
        "codon2_commonality.png",
        "figure_components/codon2_commonality.png",
        "codon-2 commonality summary",
    ),
    (
        "codon2_phylo_summary.png",
        "figure_components/codon2_phylo_summary.png",
        "codon-2 phylogenetic summary",
    ),
    (
        "codon2_pagel_lambda.png",
        "figure_components/codon2_pagel_lambda.png",
        "codon-2 Pagel-lambda summary",
    ),
    (
        "tis_context_clr_pca_arthropod_labels.png",
        "figure_components/tis_context_clr_pca_arthropod_labels.png",
        "arthropod-labelled clr-PCA panels",
    ),
]

COMBINED_FIGURES = [
    (
        "codon2_model_comparison_combined.png",
        [
            ("A", "figure_components/codon2_model_r2.png"),
            ("B", "figure_components/codon2_cv_delta_elpd.png"),
        ],
        "codon-2 model fit and cross-validation",
    ),
    (
        "codon2_universal_coefficients_combined.png",
        [
            ("A", "figure_components/codon2_nucleotide_effects.png"),
            ("B", "figure_components/codon2_amino_acid_effects.png"),
        ],
        "codon-2 universal nucleotide and amino-acid coefficients",
    ),
]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a bold sans font if available; otherwise use Pillow's default."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Bold.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def resize_to_height(image: Image.Image, target_height: int) -> Image.Image:
    """Resize an image to `target_height` while preserving its aspect ratio."""
    if image.height == target_height:
        return image
    target_width = round(image.width * target_height / image.height)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    return image.resize((target_width, target_height), resampling)


def combine_horizontal(
    panels: list[tuple[str, Path]],
    output_path: Path,
    *,
    gap: int = 80,
    margin: int = 65,
    label_band: int = 165,
    label_size: int = 112,
) -> None:
    """Combine PNG panels horizontally with manuscript-style panel labels."""
    images = [(label, Image.open(path).convert("RGB")) for label, path in panels]
    target_height = max(image.height for _, image in images)
    images = [(label, resize_to_height(image, target_height)) for label, image in images]
    total_width = sum(image.width for _, image in images) + gap * (len(images) - 1) + 2 * margin
    total_height = target_height + label_band + margin

    canvas = Image.new("RGB", (total_width, total_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = load_font(label_size)
    x = margin
    for label, image in images:
        draw.text((x, 26), label, fill="black", font=font)
        canvas.paste(image, (x, label_band))
        x += image.width + gap
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, dpi=(300, 300))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ANALYSIS_ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ANALYSIS_ROOT / "figures")
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required figure component: {path}")


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ANALYSIS_ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for output_name, relative_source, description in DIRECT_FIGURES:
        source = args.results_dir / relative_source
        destination = args.figures_dir / output_name
        require_file(source)
        shutil.copy2(source, destination)
        manifest_rows.append(
            {
                "filename": output_name,
                "source": display_path(source),
                "description": description,
                "bytes": destination.stat().st_size,
            }
        )

    for output_name, panel_specs, description in COMBINED_FIGURES:
        output_path = args.figures_dir / output_name
        panels = []
        for label, relative_source in panel_specs:
            source = args.results_dir / relative_source
            require_file(source)
            panels.append((label, source))
        combine_horizontal(panels, output_path)
        manifest_rows.append(
            {
                "filename": output_name,
                "source": "; ".join(
                    display_path(args.results_dir / source) for _, source in panel_specs
                ),
                "description": description,
                "bytes": output_path.stat().st_size,
            }
        )

    manifest = pd.DataFrame(manifest_rows).sort_values("filename")
    manifest.to_csv(args.figures_dir / "figure_manifest.csv", index=False)
    print(f"Wrote {len(manifest_rows)} manuscript-facing figures to {args.figures_dir}")


if __name__ == "__main__":
    main()
