import pandas as pd
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "data_raw" / "species_information"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "data_processed" / "transcripts"
LOCAL_CONTEXT_DIR = PROJECT_ROOT / "data" / "data_processed" / "local_start_codon_context"
ALIGNMENTS_DIR = LOCAL_CONTEXT_DIR / "alignments"
BG_FREQ_NON_CODING_DIR = LOCAL_CONTEXT_DIR / "background_frequencies" / "non_coding_regions"
BG_FREQ_CODON_POS1_DIR = LOCAL_CONTEXT_DIR / "background_frequencies" / "codon_position_1"
BG_FREQ_CODON_POS2_DIR = LOCAL_CONTEXT_DIR / "background_frequencies" / "codon_position_2"
BG_FREQ_CODON_POS3_DIR = LOCAL_CONTEXT_DIR / "background_frequencies" / "codon_position_3"
FREQ_MATRICES_UNCORRECTED_DIR = LOCAL_CONTEXT_DIR / "frequency_matrices" / "uncorrected"
FREQ_MATRICES_CORRECTED_DIR = LOCAL_CONTEXT_DIR / "frequency_matrices" / "corrected"

for _dir in [
    ALIGNMENTS_DIR,
    BG_FREQ_NON_CODING_DIR,
    BG_FREQ_CODON_POS1_DIR,
    BG_FREQ_CODON_POS2_DIR,
    BG_FREQ_CODON_POS3_DIR,
    FREQ_MATRICES_UNCORRECTED_DIR,
    FREQ_MATRICES_CORRECTED_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

def extract_background_counts(nucleotides_background_count, count_vector, window_seq):
	"""
	Extracts background counts of each nucleotide in a given sequence window.

	Args:
		nucleotides_background_count (int): The total number of nucleotides in the background sequences.
		count_vector (dict): A dictionary containing the frequency of each nucleotide in the background sequences.
		window_seq (str): The sequence window to extract background frequencies from.

	Returns:
		nucleotides_background_count (int): The updated total number of nucleotides in the background sequences.
		count_vector (dict): The updated dictionary containing the counts of each nucleotide in the background sequences.
	"""

	#Extract window of sequence to base background frequency calculations on
	nucleotides_background_count += len(window_seq)

	#Count occurences of each nucleotide
	for nucleotide in ['A', 'T', 'G', 'C']:
		count_vector[nucleotide] += window_seq.count(nucleotide)

	return nucleotides_background_count, count_vector


def extract_start_codon_information(species, upstream_nts, downstream_nts):
	"""
	Extracts information from a given species, regarding the local start codon context:
	- A txt-file with the sequences surrounding every TIS in species (local start codon context on a genomic scale)
	- A csv-file containing background frequencies of each nucleotide in species
	- A csv-file containing a frequency matrix, describing the frequency of each nucleotide on each position surrounding TIS

	Args:
		species (str): The species name to extract information from.
		upstream_nts (int): The number of nucleotides upstream a labelled TIS to extract.
		downstream_nts (int): The number of nucleotides downstream a labelled TIS to extract.

	Returns:
		tot_sequences (int): number of transcript sequences from given species.
	"""

	#Define number of local start codon context positions
	local_context_positions = upstream_nts + 3 + downstream_nts

	#Initialize outfiles and counters
	outfile_local_context_seqs = open(ALIGNMENTS_DIR / f"{species}.txt", "w")
	frequency_matrix = {i: {'A': 0, 'T': 0, 'G': 0, 'C': 0} for i in range(local_context_positions)}
	tot_sequences = 0

	outfile_background_freqs_non_coding = open(BG_FREQ_NON_CODING_DIR / f"{species}_background_frequencies_non_coding.csv", "w")
	nucleotides_background_count_non_coding = 0
	count_vector_non_coding = {'A': 0, 'T': 0, 'G': 0, 'C': 0}

	outfile_background_freqs_codon_pos1 = open(BG_FREQ_CODON_POS1_DIR / f"{species}_background_frequencies_codon_position_1.csv", "w")
	nucleotides_background_count_codon_pos1 = 0
	count_vector_codon_pos1 = {'A': 0, 'T': 0, 'G': 0, 'C': 0}

	outfile_background_freqs_codon_pos2 = open(BG_FREQ_CODON_POS2_DIR / f"{species}_background_frequencies_codon_position_2.csv", "w")
	nucleotides_background_count_codon_pos2 = 0
	count_vector_codon_pos2 = {'A': 0, 'T': 0, 'G': 0, 'C': 0}

	outfile_background_freqs_codon_pos3 = open(BG_FREQ_CODON_POS3_DIR / f"{species}_background_frequencies_codon_position_3.csv", "w")
	nucleotides_background_count_codon_pos3 = 0
	count_vector_codon_pos3 = {'A': 0, 'T': 0, 'G': 0, 'C': 0}

	try:
		#Open dataset
		df = pd.read_csv(TRANSCRIPTS_DIR / f"mRNA_transcripts_{species}.csv.gz", compression='gzip')
		for index, row in df.iterrows():
			mrna = row["Sequence"]

			TIS_position = int(row["TIS_position"])					#Extract position of TIS
			stop_codon_position = int(row["stop_codon"])

			assert "N" not in mrna, "Error: The sequence contains unknown nucleotides."
			assert mrna[TIS_position:TIS_position+3] == "ATG", "Error: TIS wrongly extracted."

			#Extract local context
			local_context_seq = mrna[TIS_position-upstream_nts:TIS_position+3+downstream_nts]

			if row["5_UTR_length_annotated"] >= 7 or pd.isna(row["5_UTR_length_annotated"]):
				#Add +1 to the given nucleotide on a given position
				for position, nucleotide in enumerate(local_context_seq):
					frequency_matrix[position][nucleotide] += 1

				#####Create alignment file (local start codon context subsequences)#####
				#Write subsequence in flat file format; remove ATG for purpose of sequence logo heights
				outfile_local_context_seqs.write(mrna[TIS_position-7:TIS_position]+ "---"+mrna[TIS_position+3:TIS_position+7]+"\n") #Inspect context of TIS including 7 nts upstream and 7 nts downstream of TIS
				tot_sequences += 1 #Count sequences

			#####Create background frequency vectors for each defined distribution#####
			nucleotides_background_count_non_coding, count_vector_non_coding = extract_background_counts(nucleotides_background_count_non_coding, count_vector_non_coding, mrna[TIS_position-300:TIS_position])				#Extract nucleotide counts from upstream, non-coding region
			nucleotides_background_count_codon_pos1, count_vector_codon_pos1 = extract_background_counts(nucleotides_background_count_codon_pos1, count_vector_codon_pos1, mrna[TIS_position:stop_codon_position:3])		#Extract nucleotide counts from 1st codon position in mRNA
			nucleotides_background_count_codon_pos2, count_vector_codon_pos2 = extract_background_counts(nucleotides_background_count_codon_pos2, count_vector_codon_pos2, mrna[TIS_position+1:stop_codon_position:3])		#Extract nucleotide counts from 2nd codon position in mRNA
			nucleotides_background_count_codon_pos3, count_vector_codon_pos3 = extract_background_counts(nucleotides_background_count_codon_pos3, count_vector_codon_pos3, mrna[TIS_position+2:stop_codon_position:3])		#Extract nucleotide counts from 3rd codon position in mRNA

		#Convert count matrix to frequency matrix
		for position in range(local_context_positions):
			for nucleotide in ['A', 'T', 'G', 'C']:
				frequency_matrix[position][nucleotide] /= tot_sequences

		#Save frequency matrix as csv
		freq_matrix_df = pd.DataFrame.from_dict(frequency_matrix, orient='index', columns=['A', 'T', 'G', 'C'])
		freq_matrix_transposed = freq_matrix_df.T
		freq_matrix_transposed.to_csv(FREQ_MATRICES_UNCORRECTED_DIR / f"{species}_freq_matrix.csv")

		#Convert background nucleotide counts to frequencies
		for nucleotide in ['A', 'T', 'G', 'C']:
			nucleotide_freq_non_coding = count_vector_non_coding[nucleotide]/nucleotides_background_count_non_coding
			nucleotide_freq_codon_pos1 = count_vector_codon_pos1[nucleotide]/nucleotides_background_count_codon_pos1
			nucleotide_freq_codon_pos2 = count_vector_codon_pos2[nucleotide]/nucleotides_background_count_codon_pos2
			nucleotide_freq_codon_pos3 = count_vector_codon_pos3[nucleotide]/nucleotides_background_count_codon_pos3

			#Write background frequencies to file
			outfile_background_freqs_non_coding.write(nucleotide+","+str(nucleotide_freq_non_coding)+"\n")
			outfile_background_freqs_codon_pos1.write(nucleotide+","+str(nucleotide_freq_codon_pos1)+"\n")
			outfile_background_freqs_codon_pos2.write(nucleotide+","+str(nucleotide_freq_codon_pos2)+"\n")
			outfile_background_freqs_codon_pos3.write(nucleotide+","+str(nucleotide_freq_codon_pos3)+"\n")

		#Close files
		outfile_local_context_seqs.close()
		outfile_background_freqs_non_coding.close()
		outfile_background_freqs_codon_pos1.close()
		outfile_background_freqs_codon_pos2.close()
		outfile_background_freqs_codon_pos3.close()

		return tot_sequences

	except FileNotFoundError:
		print(f"Error: The genomic fasta file for {species} was not found.")

	except PermissionError:
		print(f"Error: Permission denied to access the genomic fasta file.")

	except Exception as error:
		print(f"An unexpected error occurred while processing the genomic fasta file: {error}")


def calculate_corrected_frequencies(species):
	"""
	Calculate corrected nucleotide frequencies at every position of the start codon context.

	Args:
		species (str): the species name.
	"""

	#Load background frequencies of a given species (non_coding)
	background_frequencies_non_coding = pd.read_csv(BG_FREQ_NON_CODING_DIR / f"{species}_background_frequencies_non_coding.csv", header=None)
	background_frequencies_non_coding = background_frequencies_non_coding.set_index(background_frequencies_non_coding.columns[0])
	background_frequencies_non_coding_list = background_frequencies_non_coding[1].values.tolist()

    #Load background frequencies of a given species (codon position 1)
	background_frequencies_codon_position_1 = pd.read_csv(BG_FREQ_CODON_POS1_DIR / f"{species}_background_frequencies_codon_position_1.csv", header=None)
	background_frequencies_codon_position_1 = background_frequencies_codon_position_1.set_index(background_frequencies_codon_position_1.columns[0])
	background_frequencies_codon_position_1_list = background_frequencies_codon_position_1[1].values.tolist()

    #Load background frequencies of a given species (codon position 1)
	background_frequencies_codon_position_2 = pd.read_csv(BG_FREQ_CODON_POS2_DIR / f"{species}_background_frequencies_codon_position_2.csv", header=None)
	background_frequencies_codon_position_2 = background_frequencies_codon_position_2.set_index(background_frequencies_codon_position_2.columns[0])
	background_frequencies_codon_position_2_list = background_frequencies_codon_position_2[1].values.tolist()

    #Load background frequencies of a given species (codon position 1)
	background_frequencies_codon_position_3 = pd.read_csv(BG_FREQ_CODON_POS3_DIR / f"{species}_background_frequencies_codon_position_3.csv", header=None)
	background_frequencies_codon_position_3 = background_frequencies_codon_position_3.set_index(background_frequencies_codon_position_3.columns[0])
	background_frequencies_codon_position_3_list = background_frequencies_codon_position_3[1].values.tolist()

	#Load frequency matrix (Nucleotides x Positions)
	frequency_matrix = pd.read_csv(FREQ_MATRICES_UNCORRECTED_DIR / f"{species}_freq_matrix.csv")
	frequency_matrix = frequency_matrix.set_index(frequency_matrix.columns[0])

	#Store number of positions defined as start codon context
	no_positions = len(frequency_matrix.columns)
	frequency_matrix_corrected = {i: {'A': 0, 'T': 0, 'G': 0, 'C': 0} for i in range(no_positions)}

    #Find position of [1.0, 0.0, 0.0, 0.0] pattern (A in ATG)
	atg_start_pos = None
	for pos in range(no_positions):
		freqs = list(frequency_matrix[str(pos)])
		if freqs == [1.0, 0.0, 0.0, 0.0]:
			atg_start_pos = pos
			break

	if atg_start_pos is None:
		print(f"Warning: No ATG pattern found in {species}")

	#Loop over every position in the start codon context;
	#Calculate pattern-specific/corrected frequencies at position
	for position in range(no_positions):

		#Extract frequencies of each nucleotide at the given position
		freqs = list(frequency_matrix[str(position)])											   						#x_i in paper

		#Calculate corrected frequencies upstream of TIS
		if atg_start_pos is not None and position < atg_start_pos:
			#print("Correcting based on upstream region.")
			fracs_sum = sum([x / b for x, b in zip(freqs, background_frequencies_non_coding_list)])
			corrected_freqs = [(x / b)/fracs_sum for x, b in zip(freqs, background_frequencies_non_coding_list)]  		#m_i in paper
			#print(f"{position}: {corrected_freqs}\n")

		#Calculate corrected frequencies on codon position 1
		elif atg_start_pos is not None and position % 3 == atg_start_pos % 3 and position > atg_start_pos+2:
			#print("Correcting based on 1st codon position")
			fracs_sum = sum([x / b for x, b in zip(freqs, background_frequencies_codon_position_1_list)])
			corrected_freqs = [(x / b)/fracs_sum for x, b in zip(freqs, background_frequencies_codon_position_1_list)]  #m_i in paper
			#print(f"{position}: {corrected_freqs}\n")

		#Calculate corrected frequencies on codon position 2
		elif atg_start_pos is not None and position % 3 == (atg_start_pos % 3) + 1 and position > atg_start_pos+2:
			#print("Correcting based on 2nd codon position")
			fracs_sum = sum([x / b for x, b in zip(freqs, background_frequencies_codon_position_2_list)])
			corrected_freqs = [(x / b)/fracs_sum for x, b in zip(freqs, background_frequencies_codon_position_2_list)]  #m_i in paper
			#print(f"{position}: {corrected_freqs}\n")

		#Calculate corrected frequencies on codon position 3
		elif atg_start_pos is not None and position % 3 == (atg_start_pos % 3) - 1 and position > atg_start_pos+2:
			#print("Correcting based on 3rd codon position")
			fracs_sum = sum([x / b for x, b in zip(freqs, background_frequencies_codon_position_3_list)])
			corrected_freqs = [(x / b)/fracs_sum for x, b in zip(freqs, background_frequencies_codon_position_3_list)]  #m_i in paper
			#print(f"{position}: {corrected_freqs}\n")

		#For start codon ATG positions
		elif position in [atg_start_pos, atg_start_pos+1, atg_start_pos+2]:
			#print("Start codon positions")
			corrected_freqs = freqs
			#print(f"{position}: {freqs}\n")

		else:
			raise AssertionError

		for i, nucleotide in enumerate(['A', 'T', 'G', 'C']):
			frequency_matrix_corrected[position][nucleotide] = corrected_freqs[i]

	#Save frequency matrix as csv
	freq_matrix_corrected_df = pd.DataFrame.from_dict(frequency_matrix_corrected, orient='index', columns=['A', 'T', 'G', 'C'])
	freq_matrix_corrected_transposed = freq_matrix_corrected_df.T
	freq_matrix_corrected_transposed.to_csv(FREQ_MATRICES_CORRECTED_DIR / f"{species}_freq_matrix.csv")


def __main__():
	"""
	Main function to extract local start codon context information for all species.
	"""

	infile_seq_counts = open(LOCAL_CONTEXT_DIR / "sequence_counts.csv", "w")

	#Extract dict with species and belonging group
	#Read the CSV file into a DataFrame
	species_list = list(pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")["Species"])

	#Generate data for all species in dataset
	for species in tqdm(species_list, desc=f"Processing species..."):
		tot_sequences_species = extract_start_codon_information(species=species,
																upstream_nts=10,
																downstream_nts=10)

		infile_seq_counts.write(species+","+str(tot_sequences_species)+"\n")

		calculate_corrected_frequencies(species)

	infile_seq_counts.close()

if __name__ == "__main__":
	__main__()
