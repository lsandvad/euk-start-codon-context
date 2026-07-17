# Composition-corrected analysis of eukaryotic start-codon contexts reveals conserved and lineage-associated initiation signals

![Graphical Abstract](analysis/results/figures/graphical_abstract.png)

This repository contains the source code used in the manuscript *Composition-corrected analysis of eukaryotic start-codon contexts reveals conserved and lineage-associated initiation signals*.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

The following versions were used to produce the results in the manuscript:

| Package | Version |
|---------|---------|
| `pandas` | `2.3.3` |
| `numpy` | `2.2.6` |
| `matplotlib` | `3.10.3` |
| `seaborn` | `0.13.2` |
| `scipy` | `1.15.3` |
| `logomaker` | `0.8.7` |
| `tqdm` | `4.67.1` |

## Repository structure

```
analysis/
  scripts/    numbered pipeline scripts (run in order)
  src/        shared library functions
  results/    figures and other outputs from scripts
data/
  raw/        species information and unprocessed input files
  processed/  intermediate data produced by the scripts
results/
```

## Scripts

Scripts are in `analysis/scripts/` and should be run in numerical order.

### Data extraction (output to `data/processed/`)

**1. `1_extract_annotations.py`**
Parses GFF annotation files to extract protein-coding transcript annotations for each species.

**2. `2_extract_mRNA.py`**
Extracts mRNA sequences and associated metadata (TIS position, stop codon position, UTR length) from genome FASTA files.

> Scripts 1 and 2 require raw genome sequences and annotations, which are not included in this repository. They can be downloaded from the [NCBI RefSeq FTP server](https://ftp.ncbi.nlm.nih.gov/genomes/refseq/).

**3. `3_extract_local_context_info.py`**
Computes position-wise nucleotide frequencies for the local start codon context, background nucleotide frequencies (upstream non-coding region and each codon position), and background-corrected frequencies. Produces alignment files, frequency matrices, and background frequency tables.

**4. `4_extract_counts.py`**
Extracts raw nucleotide counts at Kozak consensus positions (−7 to −1 and +7 relative to the A of ATG) and background counts from the upstream region.

**5. `5_extract_observed_codon_frequencies.py`**
Calculates observed codon frequencies at the second codon position and across the full CDS for each species. Produces `O_codon2.csv` and `O_codonCDS.csv`.

### Analysis (output to `analysis/results/figures/`)

**6. `6_make_information_logos.py`**
Generates sequence information logos for all species using both observed and background-corrected frequencies.

**7. `7_positionwise_conservation_analysis.py`**
Plots average position-wise information content and average Aitchison distance across all species, comparing observed and background-corrected frequencies.

**8. `8_logo_graphical_abstract.py`**
Generates the information logo figure used in the graphical abstract.

**9. `9_get_counts_and_background_frequencies.ipynb`**
Produces supplementary tables reporting sequence counts and background nucleotide distribution frequencies for each species.
### Bayesian TIS/codon-2 analyses

Scripts `10` to `16` in `analysis/scripts/` reproduce the compositional
Bayesian TIS/codon-2 analyses and associated manuscript figures. See
`BAYESIAN_ANALYSIS_README.md` for inputs, run commands, and generated outputs.

These scripts use the existing processed count and codon-frequency files under
`data/processed/`, plus small support files under
`data/processed/bayesian_tis_codon2/`. Additional Python dependencies are listed
in `requirements-bayesian.txt`; R plotting dependencies are listed in
`README_R_bayesian.md`.
