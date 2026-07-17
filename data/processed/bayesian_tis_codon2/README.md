# Bayesian TIS/codon-2 support inputs

This folder contains the small support inputs needed by the Bayesian
TIS/codon-2 analysis scripts, in addition to the processed count and codon
tables already present elsewhere in `data/processed/`.

Files:

- `species_metadata.csv`: species identifiers and TIS sequence counts.
- `species_tree.nwk`: Newick tree used for the phylogenetic covariance.
- `species_tree_tip_map.csv`: map from analysis species identifiers to tree tip
  labels.

The count and codon-composition inputs are not duplicated here. The preferred
shared-repository location for those files is:

- `data/processed/tis_position_counts.csv`
- `data/processed/upstream_background_counts.csv`
- `data/processed/O_codon2.csv`
- `data/processed/O_codonCDS.csv`

The runner scripts also accept `data/processed/counts/` for the TIS count
files and `data/processed/codon2_analysis/` for the codon-2 files.
