import sys
import warnings
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logomaker
from pathlib import Path
from collections import defaultdict
from scipy.spatial import distance

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "analysis" / "src"))
from distances import perform_clr_transformation

SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "raw" / "species_information"
FREQ_MATRICES_CORRECTED_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "frequency_matrices" / "corrected"
FREQ_MATRICES_UNCORRECTED_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "frequency_matrices" / "uncorrected"
RESULTS_DIR = PROJECT_ROOT / "analysis" / "results" / "figures" / "positionwise_distances"

POSITION_LABELS = [i - 10 for i in range(10)] + [i + 1 for i in range(13)]


def calculate_information_content(species, corrected_frequencies):
    if corrected_frequencies:
        frequency_matrix = pd.read_csv(FREQ_MATRICES_CORRECTED_DIR / f"{species}_freq_matrix.csv")
    else:
        frequency_matrix = pd.read_csv(FREQ_MATRICES_UNCORRECTED_DIR / f"{species}_freq_matrix.csv")

    frequency_matrix = frequency_matrix.set_index(frequency_matrix.columns[0])
    df_freqs = pd.DataFrame(columns=['A', 'T', 'G', 'C'])

    for position in range(23):
        freqs = list(frequency_matrix[str(position)])
        if float(0) in freqs:
            df_freqs.loc[position] = {'A': 0.25, 'T': 0.25, 'G': 0.25, 'C': 0.25}
        else:
            df_freqs.loc[position] = {'A': freqs[0], 'T': freqs[1], 'G': freqs[2], 'C': freqs[3]}

    df_freqs = df_freqs.div(df_freqs.sum(axis=1), axis=0)
    df_information = logomaker.transform_matrix(df_freqs, from_type='probability', to_type='information')
    return list(df_information[['A', 'T', 'G', 'C']].sum(axis=1))


def calculate_avg_information_content(species_list, corrected_frequencies):
    info_dict = defaultdict(float)
    for species in species_list:
        for position, value in enumerate(calculate_information_content(species, corrected_frequencies)):
            info_dict[position] += value
    for position in info_dict:
        info_dict[position] /= len(species_list)
    return dict(info_dict)


def calculate_aitchison_distances(species_list, frequencies_corrected=True):
    clr_dict = perform_clr_transformation(
        species_list=species_list,
        freq_matrices_corrected_dir=FREQ_MATRICES_CORRECTED_DIR,
        freq_matrices_uncorrected_dir=FREQ_MATRICES_UNCORRECTED_DIR,
        frequencies_corrected=frequencies_corrected,
    )

    assert species_list == list(clr_dict.keys())
    positions = list(clr_dict[species_list[0]].keys())
    aitchison_distances = {pos: 0.0 for pos in positions}

    for species1 in species_list:
        for species2 in species_list:
            if species1 == species2:
                break
            for pos in positions:
                aitchison_distances[pos] += distance.euclidean(
                    clr_dict[species1][pos], clr_dict[species2][pos]
                )

    n = len(species_list)
    pairs = n * (n - 1) / 2
    for pos in positions:
        aitchison_distances[pos] /= pairs

    return aitchison_distances


def plot_bar_comparison(values_uncorrected, values_corrected, ylabel, output_path, colors):
    fig, ax = plt.subplots(figsize=(12, 6))
    bar_width = 0.35
    pos1 = np.arange(len(values_corrected))
    pos2 = pos1 + bar_width

    ax.bar(pos1, list(values_uncorrected), bar_width, alpha=0.7, color=colors[0], label='Observed')
    ax.bar(pos2, list(values_corrected), bar_width, alpha=0.7, color=colors[1], label='Corrected for background')

    plt.xticks(np.arange(0, 23), labels=POSITION_LABELS, fontsize=12)
    plt.yticks(fontsize=12)
    plt.ylabel(ylabel, fontsize=14)
    plt.xlabel("Position", fontsize=14)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=12, frameon=True, fancybox=True, shadow=False)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_species = pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")
    species_list = list(df_species['Species'])
    colors = sns.color_palette("bright")

    info_corrected = calculate_avg_information_content(species_list, corrected_frequencies=True)
    info_uncorrected = calculate_avg_information_content(species_list, corrected_frequencies=False)
    plot_bar_comparison(
        info_uncorrected.values(), info_corrected.values(),
        ylabel="Average Information Content",
        output_path=RESULTS_DIR / "positionwise_avg_information_content.png",
        colors=colors,
    )

    dist_corrected = calculate_aitchison_distances(species_list, frequencies_corrected=True)
    dist_uncorrected = calculate_aitchison_distances(species_list, frequencies_corrected=False)
    plot_bar_comparison(
        dist_uncorrected.values(), dist_corrected.values(),
        ylabel="Average Aitchison Distance",
        output_path=RESULTS_DIR / "positionwise_avg_distance.png",
        colors=colors,
    )
