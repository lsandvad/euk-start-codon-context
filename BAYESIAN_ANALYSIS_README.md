# Compositional Bayesian TIS/codon-2 analyses

This file documents the compositional Bayesian TIS/codon-2 analyses used in
the manuscript. These scripts start from processed inputs that are already
present in the repository, plus a small support-data folder for species counts
and tree mapping.

## Inputs

The scripts use these processed inputs. The preferred shared-repository
location is directly under `data/processed/`:

- `data/processed/tis_position_counts.csv`
- `data/processed/upstream_background_counts.csv`
- `data/processed/O_codon2.csv`
- `data/processed/O_codonCDS.csv`

For compatibility with a more subdivided layout, the runner scripts also look
for the TIS count files under `data/processed/counts/` and the codon-2 files
under `data/processed/codon2_analysis/`.

Additional support files:

- `data/processed/bayesian_tis_codon2/species_metadata.csv`
- `data/processed/bayesian_tis_codon2/species_tree.nwk`
- `data/processed/bayesian_tis_codon2/species_tree_tip_map.csv`

## Setup

Install the repository's existing Python requirements, then the Bayesian
requirements:

```bash
pip install -r requirements.txt
pip install -r requirements-bayesian.txt
```

Install the R plotting dependencies listed in `README_R_bayesian.md`.

## Run

From the repository root:

```bash
cd analysis
./scripts/run_bayesian_quick_check.sh
```

The quick check validates input schemas, prepares the TIS model table, runs the
deterministic clr-PCA, and prepares codon-2 model inputs without running the
expensive MCMC fits.

For the full manuscript-scale run:

```bash
cd analysis
./scripts/run_bayesian_all.sh
```

Full intermediate outputs are written to:

```text
analysis/results/bayesian_tis_codon2/
```

The generated manuscript-facing figures from this analysis stream are written
to:

```text
analysis/results/figures/bayesian_tis_codon2/
```

## Generated figures

The Bayesian/compositional workflow regenerates only these manuscript-facing
figures:

- `tis_clr_pca_biplot.png`
- `tis_neg3_purine_contrast.png`
- `tis_focal_universal_effects.png`
- `codon2_model_comparison_combined.png`
- `codon2_commonality.png`
- `codon2_universal_coefficients_combined.png`
- `codon2_phylo_summary.png`
- `suppl_pca_pc1_pc3.png`
- `suppl_pca_loadings_heatmap.png`
- `tis_context_clr_pca_arthropod_labels.png`
- `codon2_pagel_lambda.png`

`species_timetree.png` is used as a manuscript support figure but is not
created by these scripts.

## Script order

- `10_bayesian_tis_position_model.py`: TIS Bayesian position model.
- `11_tis_clr_pca.py`: corrected-context clr-PCA and PCA loading figures.
- `12_bayesian_codon2_models.py`: codon-2 nested Dirichlet-multinomial models.
- `13_bayesian_codon2_cross_validation.py`: species-level codon-2 cross-validation.
- `14_bayesian_codon2_phylo_summary.py`: Pagel-lambda summaries for codon-2 outputs.
- `15_make_bayesian_figures.R`: manuscript component figures from generated CSV summaries.
- `16_collect_bayesian_figures.py`: final manuscript-facing figure collection.

## Deliberately out of scope

This analysis addition does not regenerate sequence-logo figures, background
frequency tables, graphical abstract assets, manuscript PDFs, or raw
genome/annotation preprocessing outputs.
