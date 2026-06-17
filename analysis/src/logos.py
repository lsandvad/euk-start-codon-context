import logomaker
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def create_frequency_logo(species, max_height, corrected_frequencies,
                          alignments_dir, freq_matrices_corrected_dir,
                          freq_matrices_uncorrected_dir, output_path,
                          figsize=(14, 5)):
    """
    Create an information logo for sequences surrounding the start codon.

    Args:
        species (str): Species name.
        max_height (float): Maximum y-axis height in bits.
        corrected_frequencies (bool): Whether to use background-corrected frequencies.
        alignments_dir (Path): Directory containing alignment txt files.
        freq_matrices_corrected_dir (Path): Directory with corrected frequency matrices.
        freq_matrices_uncorrected_dir (Path): Directory with uncorrected frequency matrices.
        output_path (Path): Full path (including filename) to save the figure.
        figsize (tuple): Figure size as (width, height). Default (14, 5).
    """
    with open(alignments_dir / f"{species}.txt", 'r') as f:
        seqs_no = len(f.readlines())

    if corrected_frequencies:
        frequency_matrix = pd.read_csv(freq_matrices_corrected_dir / f"{species}_freq_matrix.csv")
    else:
        frequency_matrix = pd.read_csv(freq_matrices_uncorrected_dir / f"{species}_freq_matrix.csv")

    frequency_matrix = frequency_matrix.set_index(frequency_matrix.columns[0])

    df_freqs = pd.DataFrame(columns=['A', 'T', 'G', 'C'])
    for position in range(3, 17):
        freqs = list(frequency_matrix[str(position)])
        if float(0) in freqs:
            row = {'A': 0.25, 'T': 0.25, 'G': 0.25, 'C': 0.25}
        else:
            row = {'A': freqs[0], 'T': freqs[1], 'G': freqs[2], 'C': freqs[3]}
        df_freqs.loc[position] = pd.Series(row, name=position)

    df_logo = df_freqs.reset_index().rename(columns={'index': 'pos'}).iloc[:, 1:].rename_axis('pos')
    df_information = logomaker.transform_matrix(df_logo, from_type='probability', to_type='information')
    information_total = round(sum(list(df_information.sum(axis=1))), 3)

    freqs_logo = logomaker.Logo(df_information,
                                figsize=figsize,
                                width=.9,
                                vpad=.05,
                                stack_order='big_on_top',
                                color_scheme='classic')

    freqs_logo.style_spines(visible=False)
    freqs_logo.style_spines(spines=['left', 'bottom'], visible=True)
    freqs_logo.ax.set_xticks(range(len(df_information)))
    freqs_logo.ax.set_xticklabels(['%+d' % x for x in range(-7, 8) if x != 0], fontsize=12)
    freqs_logo.ax.set_yticks(np.linspace(0, max_height, int(max_height * 10 + 1)))
    freqs_logo.ax.set_yticklabels(
        ['%.1f' % y for y in np.linspace(0, max_height, int(max_height * 10 + 1))],
        fontsize=12)

    species_title = species.replace('_', ' ').capitalize()
    freqs_logo.ax.set_title(species_title, fontsize=17, fontstyle='italic')

    plt.figtext(0.51, 0.83,
                f"(n={seqs_no}, I={information_total} bits)",
                wrap=True, horizontalalignment='center', fontsize=12)

    plt.savefig(output_path)
    plt.close()
