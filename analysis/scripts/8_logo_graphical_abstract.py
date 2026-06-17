import sys
import matplotlib
matplotlib.use('Agg')
import pandas as pd
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "analysis" / "src"))
from logos import create_frequency_logo

SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "raw" / "species_information"
ALIGNMENTS_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "alignments"
FREQ_MATRICES_CORRECTED_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "frequency_matrices" / "corrected"
FREQ_MATRICES_UNCORRECTED_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "frequency_matrices" / "uncorrected"
OUTPUT_DIR = PROJECT_ROOT / "analysis" / "results" / "figures" / "graphical_abstract"

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_species = pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")
    species_dict_corrected = df_species.set_index('Species')['logo_height_paper_corrected'].to_dict()
    species_dict_uncorrected = df_species.set_index('Species')['logo_height_paper_uncorrected'].to_dict()
    species_list = list(species_dict_corrected.keys())

    for species in tqdm(species_list, desc="Generating corrected logos"):
        create_frequency_logo(
            species=species,
            max_height=species_dict_corrected[species],
            corrected_frequencies=True,
            alignments_dir=ALIGNMENTS_DIR,
            freq_matrices_corrected_dir=FREQ_MATRICES_CORRECTED_DIR,
            freq_matrices_uncorrected_dir=FREQ_MATRICES_UNCORRECTED_DIR,
            output_path=OUTPUT_DIR / f"{species}_corrected.svg",
            figsize=(8, 8),
        )

    for species in tqdm(species_list, desc="Generating uncorrected logos"):
        create_frequency_logo(
            species=species,
            max_height=species_dict_uncorrected[species],
            corrected_frequencies=False,
            alignments_dir=ALIGNMENTS_DIR,
            freq_matrices_corrected_dir=FREQ_MATRICES_CORRECTED_DIR,
            freq_matrices_uncorrected_dir=FREQ_MATRICES_UNCORRECTED_DIR,
            output_path=OUTPUT_DIR / f"{species}_uncorrected.svg",
            figsize=(8, 8),
        )
