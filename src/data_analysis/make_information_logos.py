import matplotlib
matplotlib.use('Agg')
import logomaker
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "data_raw" / "species_information"
LOCAL_CONTEXT_DIR = PROJECT_ROOT / "data" / "data_processed" / "local_start_codon_context"
ALIGNMENTS_DIR = LOCAL_CONTEXT_DIR / "alignments"
FREQ_MATRICES_CORRECTED_DIR = LOCAL_CONTEXT_DIR / "frequency_matrices" / "corrected"
FREQ_MATRICES_UNCORRECTED_DIR = LOCAL_CONTEXT_DIR / "frequency_matrices" / "uncorrected"
RESULTS_LOGOS_CORRECTED_DIR = PROJECT_ROOT / "results" / "information_logos_corrected"
RESULTS_LOGOS_UNCORRECTED_DIR = PROJECT_ROOT / "results" / "information_logos_uncorrected"

def create_frequency_logo(species, max_height, corrected_frequencies):
	"""
	Create information logos for sequences surrounding the start codon, either with or without background nucleotide frequencies.

	Args:
		species (str): name of species to create logo for.
		max_height (float): the height in bits to show information logo for.
		corrected_frequencies (True/False): determines whether the produced logos should be corrected for background frequencies.
	"""

	with open(ALIGNMENTS_DIR / f"{species}.txt", 'r') as file:
		sequences = file.readlines()
		seqs_no = len(sequences)

	#Load frequency matrix (Nucleotides x Positions)
	#background-corrected frequencies
	if corrected_frequencies:
		frequency_matrix = pd.read_csv(FREQ_MATRICES_CORRECTED_DIR / f"{species}_freq_matrix.csv")
	#uncorrected frequencies
	else:
		frequency_matrix = pd.read_csv(FREQ_MATRICES_UNCORRECTED_DIR / f"{species}_freq_matrix.csv")

	frequency_matrix = frequency_matrix.set_index(frequency_matrix.columns[0])

	#Initialize an empty DataFrame to store nucleotide frequencies
	#at each position in the start codon context
	df_freqs = pd.DataFrame(columns=['A', 'T', 'G', 'C'])

	#Loop over every position in the start codon context
	for position in range(3, 17):

		#Extract frequencies of each nucleotide at the given position
		freqs = list(frequency_matrix[str(position)])

		#Remove information at "ATG" start codon
		if float(0) in freqs:

			#Save nucleotide frequencies at given position to dataframe
			corrected_freq_position = {'A': 0.25, 'T': 0.25, 'G': 0.25, 'C': 0.25}
			corrected_freq_position = pd.Series(corrected_freq_position, name=position)
			df_freqs.loc[position] = corrected_freq_position

		#Calculate corrected frequencies at all other positions
		else:
			#Save nucleotide frequencies at given position to dataframe
			corrected_freq_position = {'A': freqs[0], 'T': freqs[1], 'G': freqs[2], 'C': freqs[3]}
			corrected_freq_position = pd.Series(corrected_freq_position, name=position)
			df_freqs.loc[position] = corrected_freq_position

	df_logo = df_freqs

	#Clean up dataframe to get correct format for logomaker
	df_logo = df_logo.reset_index().rename(columns={'index': 'pos'})
	df_logo = df_logo.iloc[:, 1:]
	df_logo = df_logo.rename_axis('pos')

	#transform frequencies to information content (bits)
	df_information = logomaker.transform_matrix(df_logo, from_type='probability', to_type='information')

	#Get sum of all elements in information df
	information_total = round(sum(list(df_information.sum(axis=1))), 3)

	#Create Logo object
	freqs_logo = logomaker.Logo(df_information,
	                         figsize=(14, 5),
	                         width=.9,
	                         vpad=.05,
	                         stack_order='big_on_top',
	                         color_scheme='classic')

	#Style using Logo methods; define lines
	freqs_logo.style_spines(visible=False)
	freqs_logo.style_spines(spines=['left', 'bottom'], visible=True)

	#Style using Axes methods
	# Add horizontal line at y=0.1
	#freqs_logo.ax.axhline(y=0.1, color='red', linestyle='--', alpha=0.7, linewidth=1)
	freqs_logo.ax.set_xticks(range(len(df_information)))
	freqs_logo.ax.set_xticklabels(['%+d' % x for x in range(-7, 8) if x != 0], fontsize=12)
	freqs_logo.ax.set_yticks(np.linspace(0, max_height, int(max_height * 10 + 1)))
	freqs_logo.ax.set_yticklabels(
    ['%.1f' % y for y in np.linspace(0, max_height, int(max_height * 10 + 1))],  # Customize formatting if needed
    fontsize=12)

	#freqs_logo.ax.set_ylabel('Information (bits)', fontsize=14)

	#Clean up species name for title
	species_title = species.replace('_', ' ').capitalize()
	freqs_logo.ax.set_title(species_title, fontsize=17, fontstyle='italic')

	plt.figtext(0.51, 0.83,  # x, y coordinates (0.5 is center)
            f"(n={seqs_no}, I={information_total} bits)",  # Text to display
            wrap=True, horizontalalignment='center', fontsize=12)

	#Save logo
	if corrected_frequencies:
		plt.savefig(RESULTS_LOGOS_CORRECTED_DIR / f"{species}_corrected.png")
	else:
		plt.savefig(RESULTS_LOGOS_UNCORRECTED_DIR / f"{species}_uncorrected.png")

	plt.close()

if __name__ == "__main__":
	RESULTS_LOGOS_CORRECTED_DIR.mkdir(parents=True, exist_ok=True)
	RESULTS_LOGOS_UNCORRECTED_DIR.mkdir(parents=True, exist_ok=True)

	#Read the CSV file into a DataFrame
	df_species = pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")

	###Generated corrected logos###
	#Create a dictionary from the DataFrame with "Species" as keys and "Group" as values
	species_dict_corrected = df_species.set_index('Species')['logo_height_paper_corrected'].to_dict()
	species_list = list(species_dict_corrected.keys())

	for species in tqdm(species_list, desc="Generating corrected logos"):
		create_frequency_logo(species=species,
							max_height=species_dict_corrected[species],
							corrected_frequencies=True)
		

	###Generate uncorrected logos###
	#Create a dictionary from the DataFrame with "Species" as keys and "Group" as values
	species_dict_uncorrected = df_species.set_index('Species')['logo_height_paper_uncorrected'].to_dict()

	for species in tqdm(species_list, desc="Generating uncorrected logos"):
		create_frequency_logo(species=species,
							max_height=species_dict_uncorrected[species],
							corrected_frequencies=False)
