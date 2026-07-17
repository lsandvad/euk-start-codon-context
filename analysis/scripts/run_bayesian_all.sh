#!/usr/bin/env bash
set -euo pipefail

ANALYSIS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ANALYSIS_ROOT"

RESULTS_DIR="${RESULTS_DIR:-$ANALYSIS_ROOT/results/bayesian_tis_codon2}"
FIGURES_DIR="${FIGURES_DIR:-$ANALYSIS_ROOT/results/figures/bayesian_tis_codon2}"
DATA_ROOT="${DATA_ROOT:-${DATA_DIR:-$ANALYSIS_ROOT/../data/processed}}"

CODON2_DATA_DIR="${CODON2_DATA_DIR:-$DATA_ROOT}"
if [[ ! -f "$CODON2_DATA_DIR/O_codon2.csv" \
    && -f "$DATA_ROOT/codon2_analysis/O_codon2.csv" ]]; then
  CODON2_DATA_DIR="$DATA_ROOT/codon2_analysis"
elif [[ ! -f "$CODON2_DATA_DIR/O_codon2.csv" \
    && -f "$ANALYSIS_ROOT/../O_codon2.csv" ]]; then
  CODON2_DATA_DIR="$ANALYSIS_ROOT/.."
fi

COUNTS_DATA_DIR="${COUNTS_DATA_DIR:-$DATA_ROOT}"
if [[ ! -f "$COUNTS_DATA_DIR/tis_position_counts.csv" \
    && -f "$DATA_ROOT/counts/tis_position_counts.csv" ]]; then
  COUNTS_DATA_DIR="$DATA_ROOT/counts"
fi

SUPPORT_DATA_DIR="${SUPPORT_DATA_DIR:-$DATA_ROOT}"
if [[ ! -f "$SUPPORT_DATA_DIR/species_metadata.csv" \
    && -f "$DATA_ROOT/bayesian_tis_codon2/species_metadata.csv" ]]; then
  SUPPORT_DATA_DIR="$DATA_ROOT/bayesian_tis_codon2"
elif [[ ! -f "$SUPPORT_DATA_DIR/species_metadata.csv" \
    && -f "$ANALYSIS_ROOT/../data/processed/bayesian_tis_codon2/species_metadata.csv" ]]; then
  SUPPORT_DATA_DIR="$ANALYSIS_ROOT/../data/processed/bayesian_tis_codon2"
fi

POSITION_COUNTS="${POSITION_COUNTS:-$COUNTS_DATA_DIR/tis_position_counts.csv}"
if [[ -z "${UPSTREAM_BACKGROUND_COUNTS:-}" ]]; then
  UPSTREAM_BACKGROUND_COUNTS="$COUNTS_DATA_DIR/upstream_background_counts.csv"
fi
SPECIES_METADATA="${SPECIES_METADATA:-$SUPPORT_DATA_DIR/species_metadata.csv}"
if [[ ! -f "$SPECIES_METADATA" \
    && -f "$ANALYSIS_ROOT/../final_latex_manuscript/elsarticle-main.tex" ]]; then
  SPECIES_METADATA="$ANALYSIS_ROOT/../final_latex_manuscript/elsarticle-main.tex"
fi
TREE="${TREE:-$SUPPORT_DATA_DIR/species_tree.nwk}"
if [[ ! -f "$TREE" && -f "$ANALYSIS_ROOT/../species_tree.nwk" ]]; then
  TREE="$ANALYSIS_ROOT/../species_tree.nwk"
fi
TIP_MAP="${TIP_MAP:-$SUPPORT_DATA_DIR/species_tree_tip_map.csv}"
if [[ ! -f "$TIP_MAP" && -f "$ANALYSIS_ROOT/../species_tree_tip_map.csv" ]]; then
  TIP_MAP="$ANALYSIS_ROOT/../species_tree_tip_map.csv"
fi

CHAINS="${CHAINS:-4}"
CORES="${CORES:-1}"
TIS_DRAWS="${TIS_DRAWS:-3000}"
TIS_TUNE="${TIS_TUNE:-3000}"
TIS_TARGET_ACCEPT="${TIS_TARGET_ACCEPT:-0.995}"
TIS_MAX_TREEDEPTH="${TIS_MAX_TREEDEPTH:-16}"
CODON_DRAWS="${CODON_DRAWS:-2000}"
CODON_TUNE="${CODON_TUNE:-2000}"
CODON_TARGET_ACCEPT="${CODON_TARGET_ACCEPT:-0.99}"
CODON_MAX_TREEDEPTH="${CODON_MAX_TREEDEPTH:-14}"
PHYLO_DRAWS="${PHYLO_DRAWS:-3000}"
PHYLO_TUNE="${PHYLO_TUNE:-3000}"
PHYLO_TARGET_ACCEPT="${PHYLO_TARGET_ACCEPT:-0.99}"

python scripts/10_bayesian_tis_position_model.py \
  --data-dir "$CODON2_DATA_DIR" \
  --position-counts "$POSITION_COUNTS" \
  --upstream-background-counts "$UPSTREAM_BACKGROUND_COUNTS" \
  --species-metadata "$SPECIES_METADATA" \
  --tree "$TREE" \
  --tip-map "$TIP_MAP" \
  --output-dir "$RESULTS_DIR/tis_position" \
  --draws "$TIS_DRAWS" \
  --tune "$TIS_TUNE" \
  --chains "$CHAINS" \
  --cores "$CORES" \
  --target-accept "$TIS_TARGET_ACCEPT" \
  --max-treedepth "$TIS_MAX_TREEDEPTH"

python scripts/11_tis_clr_pca.py \
  --input-table "$RESULTS_DIR/tis_position/tis_lnm_input_table.csv" \
  --output-dir "$RESULTS_DIR/tis_pca" \
  --label-groups

python scripts/12_bayesian_codon2_models.py \
  --data-dir "$CODON2_DATA_DIR" \
  --species-metadata "$SPECIES_METADATA" \
  --output-dir "$RESULTS_DIR/codon2_models" \
  --draws "$CODON_DRAWS" \
  --tune "$CODON_TUNE" \
  --chains "$CHAINS" \
  --cores "$CORES" \
  --target-accept "$CODON_TARGET_ACCEPT" \
  --max-treedepth "$CODON_MAX_TREEDEPTH"

python scripts/13_bayesian_codon2_cross_validation.py \
  --data-dir "$CODON2_DATA_DIR" \
  --species-metadata "$SPECIES_METADATA" \
  --output-dir "$RESULTS_DIR/codon2_cv" \
  --draws "$CODON_DRAWS" \
  --tune "$CODON_TUNE" \
  --chains "$CHAINS" \
  --cores "$CORES" \
  --target-accept "$CODON_TARGET_ACCEPT" \
  --max-treedepth "$CODON_MAX_TREEDEPTH"

python scripts/14_bayesian_codon2_phylo_summary.py \
  --codon-dir "$RESULTS_DIR/codon2_models" \
  --tree "$TREE" \
  --tip-map "$TIP_MAP" \
  --output-dir "$RESULTS_DIR/codon2_phylo" \
  --draws "$PHYLO_DRAWS" \
  --tune "$PHYLO_TUNE" \
  --chains "$CHAINS" \
  --cores "$CORES" \
  --target-accept "$PHYLO_TARGET_ACCEPT"

ANALYSIS_ROOT="$ANALYSIS_ROOT" RESULTS_DIR="$RESULTS_DIR" Rscript scripts/15_make_bayesian_figures.R
python scripts/16_collect_bayesian_figures.py \
  --results-dir "$RESULTS_DIR" \
  --figures-dir "$FIGURES_DIR"

echo "Full analysis complete."
echo "Manuscript-facing figures are in: $FIGURES_DIR"
