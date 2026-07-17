#!/usr/bin/env bash
set -euo pipefail

ANALYSIS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ANALYSIS_ROOT"

RESULTS_DIR="${RESULTS_DIR:-$ANALYSIS_ROOT/results/bayesian_tis_codon2}"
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

python scripts/10_bayesian_tis_position_model.py \
  --data-dir "$CODON2_DATA_DIR" \
  --position-counts "$POSITION_COUNTS" \
  --upstream-background-counts "$UPSTREAM_BACKGROUND_COUNTS" \
  --species-metadata "$SPECIES_METADATA" \
  --tree "$TREE" \
  --tip-map "$TIP_MAP" \
  --output-dir "$RESULTS_DIR/tis_position" \
  --prepare-only

python scripts/11_tis_clr_pca.py \
  --input-table "$RESULTS_DIR/tis_position/tis_lnm_input_table.csv" \
  --output-dir "$RESULTS_DIR/tis_pca" \
  --label-groups

python scripts/12_bayesian_codon2_models.py \
  --data-dir "$CODON2_DATA_DIR" \
  --species-metadata "$SPECIES_METADATA" \
  --output-dir "$RESULTS_DIR/codon2_models" \
  --prepare-only

echo "Quick check completed for processed inputs under: $DATA_ROOT"
echo "Codon-2 data: $CODON2_DATA_DIR"
echo "TIS count data: $COUNTS_DATA_DIR"
echo "Support data: $SUPPORT_DATA_DIR"
echo "TIS/PCA outputs are in: $RESULTS_DIR/tis_position and $RESULTS_DIR/tis_pca"
echo "Codon-2 prepared inputs are in: $RESULTS_DIR/codon2_models"
