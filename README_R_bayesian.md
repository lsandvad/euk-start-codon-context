# R plotting dependencies

Most computation in this bundle is Python/PyMC. R is only used for a small
plotting layer that turns generated CSV summaries into manuscript-style panels.

Install the required R packages with:

```r
install.packages(c("bayesplot", "ggplot2", "ggrepel"))
```

Then run the plotting step from `analysis/` after the Python models have
produced `results/`:

```bash
ANALYSIS_ROOT="$PWD" \
  RESULTS_DIR="$PWD/results/bayesian_tis_codon2" \
  Rscript scripts/15_make_bayesian_figures.R
```

The R script writes intermediate figure panels to `results/figure_components/`.
The final manuscript-facing figures are collected by:

```bash
python scripts/16_collect_bayesian_figures.py
```
