import gzip
import json
import pandas as pd
import multiprocessing
import sys
import traceback
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GFF_DIR = PROJECT_ROOT / "data" / "data_raw" / "genomic_gff"
FNA_DIR = PROJECT_ROOT / "data" / "data_raw" / "genomic_fna"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "data_processed" / "transcripts_info"
TRANSCRIPTS_OUT_DIR = PROJECT_ROOT / "data" / "data_processed" / "transcripts"
SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "data_raw" / "species_information"


class ExtractSequences:
	"""
	Extract mRNA sequences, label the translation initiation site (TIS), and extract additional information for the final dataset.	
	"""

	def __init__(self, species):
		"""
        Initialize the ExtractSequences class.
		"""
		self.species = species
		self.chromosome_dict = {}

	def load_annotation_info_dict(self):
		"""
		Load the mRNA annotation information extraced from gff-file in dict. 
		"""

		try:
			with gzip.open(TRANSCRIPTS_DIR / f"{self.species}_dict.json.gz", "rt") as dict_file:
				annotations_dict = json.load(dict_file)

				return annotations_dict
	
		except FileNotFoundError:
			print(f"Error: The annotation file for {self.species} was not found.", flush = True)

			return None

		except json.JSONDecodeError as error:
			print(f"Error decoding JSON for {self.species}: {error}", flush = True)

			return None

		except Exception as error:
			print(f"An unexpected error occurred for {self.species}: {error}", flush = True)

			return None

	def get_TIS_positions_gene(self):
		"""
		Get a list of all TISs from splice variants arising from each gene.

		Returns: 
			gene_TIS_positions (dict): Dict with all TIS positions of a given gene (due to isoforms).
		"""

		#Initialize
		gene_TIS_positions = {}

		with gzip.open(TRANSCRIPTS_DIR / f"{self.species}_dict.json.gz", "rt") as dict_file:
			annotations_dict = json.load(dict_file)

			#Collect all TIS positions from isoforms of each gene, store in dict
			for key, value in annotations_dict.items():
				gene_name = value.get('gene')
				strand = value.get('Strand')
				CDS = value.get("CDS_pos")

				#Template strand
				if strand == "+":
					TIS = CDS[0][0] 		#TIS is start coordinate of first CDS
				#Complement strand
				else: 
					TIS = CDS[0][-1] 		#TIS is end coordinate on first CDS (highest position, complement strand)
				
				#Initialize for given gene
				if gene_name not in gene_TIS_positions.keys():
					gene_TIS_positions[gene_name] = []
					gene_TIS_positions[gene_name].append(TIS)
				else:
					if TIS not in gene_TIS_positions[gene_name]:
						gene_TIS_positions[gene_name].append(TIS)

		return gene_TIS_positions


	def reverse_complement(self, seq): 
		"""
		Take the reverse complement of a sequence for mRNAs located on the complement strand.

		Args:
			seq (str): The sequence to take reversed complement of. 

		Returns:
			reversed_complement (str): The reverse complement of the input sequence.
		"""
		
		#Map basepairs
		complement_map = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C', 'N': 'N',
						  'a': 't', 't': 'a', 'c': 'g', 'g': 'c', 'n': 'n',
						  'R': 'N', 'K': 'N', 'Y': 'N', 'S': 'N', 'W': 'N', 
						  'r': 'n', 'k': 'n', 'y': 'n', 's': 'n', 'w': 'n',
						  'M': 'N',
						  'm': 'n'}
		
		#Complement sequence
		complemented_sequence = [complement_map[base] for base in seq]

		#Reverse the complemented sequence
		reversed_complement = ''.join(complemented_sequence[::-1])

		return reversed_complement


	def quality_check_extracted_sequences(self,
									  	  TIS,
										  CDS_end,
										  exon_seq, 
										  cds_ends_correct, 
										  cds_ends_wrong,
										  multiple_3_correct,
										  multiple_3_wrong,
										  stop_codon_in_cds,
										  strand,
										  genomic_ATG_coord,
										  genomic_ATG_coord_correct,
										  genomic_ATG_coord_false,
										  chromosome_seq):
		""" 
		Conduct quality checks on the extracted mRNA sequences.

		Args:
			TIS (int): The position of the translation initiation site (TIS) in the exon sequence.
			CDS_end (int): The end position of the coding sequence (CDS) in the exon sequence.
			exon_seq (str): The exon sequence from which the mRNA is extracted.
			cds_ends_correct (int): Number of transcripts in which the coding sequence ends with an actual stop codon.
			cds_ends_wrong (int): Number of transcripts in which the coding sequence ends with another codon than a stop codon.
			multiple_3_correct (int): Number of coding sequences of transcripts containing a multiple of codon triplets.
			multiple_3_wrong (int): Number of coding sequences of transcripts not containing a multiple of codon triplets.
			stop_codon_in_cds (int): Number of transcripts with an in-frame stop codon within CDS.
			strand (str): The strand of the transcript, either "+" or "-".
			genomic_ATG_coord (int): The genomic coordinate of the ATG start codon.
			genomic_ATG_coord_correct (int): Number of transcripts with correct ATG position in genomic data.
			genomic_ATG_coord_false (int): Number of transcripts with false ATG position in genomic data.
			chromosome_seq (str): The sequence of the chromosome from which the mRNA is extracted.
		"""
	
		write_transcript_annotation = True

		#CDS end position does not correspond to position in exon; something is wrong with annotation
		if CDS_end == "":
			write_transcript_annotation = False
		else:
			len_protein_coding_part = len(exon_seq[TIS:CDS_end])


		if write_transcript_annotation:
			#Check that coding sequence corresponds to a number of triplets
			if len_protein_coding_part % 3 != 0: 
				write_transcript_annotation = False									#Skip annotations with errors
				multiple_3_wrong += 1
			else: 
				multiple_3_correct += 1
									
			#Ensure that the extracted CDS ends with a stop codon (if not, there is an error in annotation)
			if exon_seq[CDS_end-3:CDS_end].lower() in ["tga", "tag", "taa"]:
				cds_ends_correct += 1
			else:
				cds_ends_wrong += 1
				write_transcript_annotation = False									#Skip annotations with errors

			codons_in_seq = int(len_protein_coding_part/3) - 1

			#Check for in-frame stop codons in sequence
			for i in range(codons_in_seq):
				if exon_seq[TIS+i*3:TIS+i*3+3].lower() in ["tga", "tag", "taa"]:
					write_transcript_annotation = False
					stop_codon_in_cds += 1
					break

			if strand == "+":
				if chromosome_seq[genomic_ATG_coord:genomic_ATG_coord+3].upper() != "ATG": #ATG (genomic coordinates)
					write_transcript_annotation = False
					genomic_ATG_coord_false += 1
				else:
					genomic_ATG_coord_correct += 1

			elif strand == "-":
				if chromosome_seq[genomic_ATG_coord:genomic_ATG_coord+3].upper() != "CAT": #reverse-complementet ATG (corresponds to genomic coordinates)
					write_transcript_annotation = False
					genomic_ATG_coord_false += 1
				else:
					genomic_ATG_coord_correct += 1



		return write_transcript_annotation, cds_ends_correct, cds_ends_wrong, multiple_3_correct, multiple_3_wrong, stop_codon_in_cds, genomic_ATG_coord_correct, genomic_ATG_coord_false

	def extract_strand_information(self, 
								   annotations_dict, 
								   transcript_id, 
								   chromosome_seq, 
								   TIS_information, 
								   cds_ends_correct, 
								   cds_ends_wrong,
								   multiple_3_correct,
								   multiple_3_wrong,
								   stop_codon_in_cds,
								   gene_TIS_positions_dict,
								   genomic_ATG_coord_correct,
								   genomic_ATG_coord_false):
		
		"""
		Extract sequence information on the respective strand of an mRNA annotation. 
		The function is run for every individual transcript.

		Args:
			annotation_dict (dict): Dict with annotations, processed from gff-file.
			transcript_id (str): The particular ID of the transcript, datapoint is extracted from. 
			chromosome_seq (str): The sequence of a landmark (scaffold, chromosome, etc. dependent on assembly).
			TIS_information (df): dataframe containing the information in the final dataset-format, for the TIS labelled ATG samples.
			cds_ends_correct (int): number of transcripts in which the coding sequence ends with an actual stop codon. 
			cds_ends_wrong (int): number of transcripts in which the coding sequence ends with another codon than a stop codon. 
			multiple_3_correct (int): number of coding sequences of transcripts containing a multiple of codon triplets.
			multiple_3_correct (int): number of coding sequences of transcripts not containing a multiple of codon triplets.
			stop_codon_in_cds (int): number of transcripts with a in-frame stop codon within CDS.
			gene_TIS_positions_dict (dict): dict with all genomic TIS positions of a given gene (due to isoforms).
			genomic_ATG_coord_correct (int): number of transcripts with correct ATG position in genomic data.
			genomic_ATG_coord_false (int): number of transcripts with false ATG position in genomic data.
		"""
		
		#Initialize for every transcript
		exon_seq_list = []
		exons_length = 0
		CDS_end = ""
		pattern = re.compile("[^ACGTagct]")
		all_TISs = []

		#get all TIS positions in gene
		gene = annotations_dict[transcript_id]["gene"]
		all_TIS_positions_gene = gene_TIS_positions_dict[gene]

		#Handle cases on template strand
		if annotations_dict[transcript_id]["Strand"] == "+": 

			strand = "+"

			#Sort lists of exon and CDS positions based on start position of each exon and CDS, respectively
			sorted_exons = sorted(annotations_dict[transcript_id]["exon_pos"], key=lambda x: x[0])
			sorted_CDS = sorted(annotations_dict[transcript_id]["CDS_pos"], key=lambda x: x[0])

			#Locate start position (TIS) and end position (stop codon) of CDS
			CDS_start = sorted_CDS[0][0]
			CDS_stop = sorted_CDS[-1][-1]
			exon_start = sorted_exons[0][0]

			genomic_ATG_coord = CDS_start-1
			
			#Loop over every exon-region in mRNA
			for exon_pos in sorted_exons:

				if exon_pos[0] <= CDS_start <= exon_pos[1]:
					#Locate TIS position in the mature mRNA (introns removed)
					TIS = exons_length + CDS_start - exon_pos[0]						#TIS: 0-index

				if exon_pos[0] <= CDS_stop <= exon_pos[1]:
					#Locate stop codon/end of CDS in the mature mRNA (introns removed)
					CDS_end = exons_length + CDS_stop - exon_pos[0] + 1					#CDS_end: 0-index

				#Store all possible TIS from gene due to isoforms (store positions in transcript)
				for TIS_position in all_TIS_positions_gene:
					if exon_pos[0] <= TIS_position <= exon_pos[1]:
						#Locates positions in the mature mRNA (introns removed)
						all_TISs.append(exons_length + TIS_position - exon_pos[0])		#TIS: 0-index

				exons_length += exon_pos[1] - exon_pos[0] + 1 							#Total length of exons in mRNA				
				exon_seq_list.append(chromosome_seq[exon_pos[0]-1:exon_pos[1]])			#The total exon sequence

			#Join list of exon chunks to full exon sequence
			exon_seq = "".join(exon_seq_list)

						#Adjust extracted sequence in cases where 5' UTR length is not annotated; add 300 nucleotides upstream and note estimated 5' UTR
			if TIS == 0:
				exon_seq = chromosome_seq[(CDS_start - 1) - 300:CDS_start-1] + exon_seq
				TIS = 300
				added_seq = 300
				all_TISs = [TIS + 300 for TIS in all_TISs] #Also adjust all possible TIS
				len_5_UTR = None
			else:
				len_5_UTR = TIS - 1
				added_seq = 0

				#When the annotated 5' UTR is shorter then 300 nucleotides, add upstream genome sequence
				if TIS < 300:
					added_seq = 300 - TIS
					exon_seq = chromosome_seq[(exon_start - 1) - added_seq:exon_start-1] + exon_seq
					TIS = TIS + added_seq
					all_TISs = [TIS + added_seq for TIS in all_TISs] #Also adjust all possible TIS

			#Conduct quality check on extracted sequence
			write_transcript_annotation, cds_ends_correct, cds_ends_wrong, \
			multiple_3_correct, multiple_3_wrong, stop_codon_in_cds, \
			genomic_ATG_coord_correct, genomic_ATG_coord_false = self.quality_check_extracted_sequences(TIS,
																										CDS_end + added_seq,
																										exon_seq, 
																										cds_ends_correct, 
																										cds_ends_wrong,
																										multiple_3_correct,
																										multiple_3_wrong,
																										stop_codon_in_cds,
																										strand,
																										genomic_ATG_coord,
																										genomic_ATG_coord_correct,
																										genomic_ATG_coord_false,
																										chromosome_seq)



		#Handle cases on complement strand
		if annotations_dict[transcript_id]["Strand"] == "-":

			strand = "-"

			#########################
			##Extract exon sequence##
			#########################
			#Sort lists of exon and CDS positions based on start position of each exon and CDS, respectively
			sorted_exons = sorted(annotations_dict[transcript_id]["exon_pos"], key=lambda x: x[0])
			sorted_CDS = sorted(annotations_dict[transcript_id]["CDS_pos"], key=lambda x: x[0])

			#Extract 300 nucleotides upstream TIS (use for cases where 5' UTR length is not annotated)
			UTR_5_seq = chromosome_seq[sorted_exons[-1][-1]:sorted_exons[-1][-1] + 300]
								
			for exon_pos in sorted_exons:
				exon_seq_list.append(chromosome_seq[exon_pos[0]-1:exon_pos[1]])					#The total exon sequence seen from the template strand

			exon_seq = ''.join(exon_seq_list)

			exons_and_5_utr_seq = exon_seq + UTR_5_seq
			#Get complement strand sequence by taking reverse complement of sequence
			exon_seq = self.reverse_complement(exon_seq)
			exons_and_5_utr_seq = self.reverse_complement(exons_and_5_utr_seq)

			#########################
			#######Extract TIS#######
			#########################
			#Sort lists of exon and CDS positions based on start position of each exon and CDS, respectively, but reversed
			sorted_exons = sorted(annotations_dict[transcript_id]["exon_pos"], key=lambda x: x[0], reverse=True)
			sorted_CDS = sorted(annotations_dict[transcript_id]["CDS_pos"], key=lambda x: x[0], reverse = True)
			
			#Locate start position (TIS) and end position (stop codon) of CDS corresponding to the ones on complement strand	
			CDS_start = sorted_CDS[0][-1]
			CDS_stop = sorted_CDS[-1][0]

			genomic_ATG_coord = CDS_start-3 #minus

			for exon_pos in sorted_exons:
				if exon_pos[0] <= CDS_start <= exon_pos[1]:
					#Locate TIS position in the mature mRNA (introns removed)
					TIS = exons_length + exon_pos[1] - CDS_start					#TIS; 0-index
				
				if exon_pos[0] <= CDS_stop <= exon_pos[1]:
					#Locate stop codon/end of CDS in the mature mRNA (introns removed)
					CDS_end = exons_length + exon_pos[1] - CDS_stop	+ 1	

				#Store all possible TIS from gene due to isoforms (store positions in transcript)
				for TIS_position in all_TIS_positions_gene:
					if exon_pos[0] <= TIS_position <= exon_pos[1]:
						#Locate TIS positions in the mature mRNA (introns removed)
						all_TISs.append(exons_length + exon_pos[1] - TIS_position)	#TIS: 0-index	

				exons_length += exon_pos[1] - exon_pos[0] + 1 						#Total length of exons in mRNA


			#Adjust extracted sequence in cases where 5' UTR length is not annotated
			if TIS == 0:
				exon_seq = exons_and_5_utr_seq
				TIS = 300
				added_seq = 300
				#all_TISs = [TIS + 300 for TIS in all_TISs] 							#Also adjust all possible TIS
				len_5_UTR = None
			else:
				len_5_UTR = TIS - 1
				added_seq = 0

				if TIS < 300:
					added_seq = 300 - TIS
					exon_seq = exons_and_5_utr_seq[added_seq:]
					TIS = TIS + added_seq
					#all_TISs = [TIS + added_seq for TIS in all_TISs] 					#Also adjust all possible TIS
			
			try:
				#Conduct quality check on extracted sequence
				write_transcript_annotation, cds_ends_correct, cds_ends_wrong, multiple_3_correct, multiple_3_wrong, stop_codon_in_cds, genomic_ATG_coord_correct, genomic_ATG_coord_false = self.quality_check_extracted_sequences(TIS,
																																																									CDS_end + added_seq,
																																																									exon_seq, 
																																																									cds_ends_correct, 
																																																									cds_ends_wrong,
																																																									multiple_3_correct,
																																																									multiple_3_wrong,
																																																									stop_codon_in_cds,
																																																									strand,
																																																									genomic_ATG_coord,
																																																									genomic_ATG_coord_correct,
																																																									genomic_ATG_coord_false,
																																																									chromosome_seq)
			except TypeError:
				write_transcript_annotation = False																																																																																																									


		#Use regular expression to find any characters other than A, C, G, or T
		result = pattern.search(exon_seq)
			
		#Make sure that sequence was correctly assigned (seq % 3 = 0 AND correct stop codon at stop_codon)
		if write_transcript_annotation:
			#Only use sequences without missing nucleotide descriptions
			if not result:
				#Only extract ATG TIS data
				if exon_seq[TIS:TIS+3] == "ATG":
					TIS_information = pd.concat([TIS_information, pd.DataFrame({'Sequence': exon_seq.upper(),													#Extracted sequence
																				'TIS_position': TIS,															#Position of ATG to predict on
																				'stop_codon': CDS_end + added_seq,												#Last position of protein coding region
																				'species': self.species,														#species
																				'annotation_source': [annotations_dict[transcript_id]["source"]],				#Source of annotation (Gnomon, RefSeq, BestRefSeq)
																				'5_UTR_length_annotated': len_5_UTR,											#Length of 5' UTR
																				'landmark_id': [annotations_dict[transcript_id]["chrom"]],						#Chromosome
																				'mrna_pos': [annotations_dict[transcript_id]["mRNA_pos"]],						#The transcript coordinates
																				'transcript_id': transcript_id,													#transcript id
																				'strand': [annotations_dict[transcript_id]["Strand"]],							#transcript strand
																			  	'ATG_genomic_position': [[genomic_ATG_coord,genomic_ATG_coord+3]],				#The TIS position (from genomic data)
																			  	'gene': [annotations_dict[transcript_id]["gene"]],								#gene name
																			  	'gene_coordinates': [annotations_dict[transcript_id]["gene_coordinates"]]})], 	#gene coordinates		
												ignore_index=True)

		return TIS_information, cds_ends_correct, cds_ends_wrong, multiple_3_correct, multiple_3_wrong, stop_codon_in_cds, genomic_ATG_coord_correct, genomic_ATG_coord_false
							

	def process_and_extract_sequences(self):
		"""
		Process and extract mRNA sequence information from an entire genomic fasta file,
		based on annotations extracted from corresponding gff-file
		"""

		try: 
			#Load dict with transcript annotations
			annotations_dict = self.load_annotation_info_dict()
			gene_TIS_positions_dict = self.get_TIS_positions_gene()

			#Initialize
			chromosome_seq_initialized = False
			extract_info = True
			cds_ends_correct = 0
			cds_ends_wrong = 0
			multiple_3_correct = 0
			multiple_3_wrong = 0
			stop_codon_in_cds = 0
			genomic_ATG_coord_false = 0
			genomic_ATG_coord_correct = 0
			counter = 0
			transcripts_no = len(annotations_dict)

			#Create empty DataFrame with column names for positive samples (TIS ATGs)
			TIS_information = pd.DataFrame(columns=['Sequence', 					#extracted mature mRNA
													'TIS_position',		 			#Position of ATG to predict on
													'stop_codon',					#stop codon position in sequence
													'species',						#species
													'annotation_source',			#Gnomon or RefSeq
													'5_UTR_length_annotated',		#The 5' UTR (if annotated)
													'landmark_id',					#landmark ID given sequence was found on
													'mrna_pos',						#mrna coordinate of sequence
													'transcript_id',				#transcript ID
													'strand',						#strand
													'ATG_genomic_position',			#The TIS position (from genomic data)
													'gene',							#gene sequence originates from
													'gene_coordinates'])			#genomic coordinates of transcript that sequence originates from

			#Open genome sequence in fasta format
			with gzip.open(FNA_DIR / f"{self.species}_genomic.fna.gz", "rt") as seq_file:
				
				#Iterate line by line
				for line in seq_file:

					#Every time a new chromosome starts
					if line.startswith(">"):

						if chromosome_seq_initialized:

							chromosome_seq = ''.join(chromosome_seq_parts)

							#Only extract from nuclear genes
							if extract_info:

								#Initialize on new for every chromosome
								transcripts_in_chromosome = []

								#Extract all correctly annotated transcripts on currently stored chromosome
								for transcript_id, transcript_info in annotations_dict.items():
									if 'chrom' in transcript_info and transcript_info['chrom'] == chrom_tag:
										transcripts_in_chromosome.append(transcript_id)

								#Loop over every transcript seperately to extract information individually
								for i in range(len(transcripts_in_chromosome)):

									counter += 1

									#Extract sample data from transcript
									TIS_information, \
									cds_ends_correct, \
									cds_ends_wrong, \
									multiple_3_correct, \
									multiple_3_wrong, \
									stop_codon_in_cds, \
									genomic_ATG_coord_correct, \
									genomic_ATG_coord_false = self.extract_strand_information(annotations_dict = annotations_dict, 
																					   transcript_id = transcripts_in_chromosome[i], 
																					   chromosome_seq = chromosome_seq, 
																					   TIS_information = TIS_information,
																					   cds_ends_correct = cds_ends_correct,
																					   cds_ends_wrong = cds_ends_wrong,
																					   multiple_3_correct = multiple_3_correct,
																					   multiple_3_wrong = multiple_3_wrong,
																					   stop_codon_in_cds = stop_codon_in_cds,
																					   gene_TIS_positions_dict = gene_TIS_positions_dict,
																					   genomic_ATG_coord_correct = genomic_ATG_coord_correct,
																					   genomic_ATG_coord_false = genomic_ATG_coord_false)
									if counter % 2000 == 0:
										print("Processed ", counter, "/", transcripts_no, "transcripts in species ", self.species, flush = True)

						#Store chromosome annotation for mapping transcripts to correct chromosome
						chrom_tag = line.split(" ")[0].strip(">")
						
						#Only store nuclear sequences
						if "mitochondrion" in line or "chloroplast" in line:
							extract_info = False
						else:
							extract_info = True

						#Re-initialize
						chromosome_seq_initialized = True
						chromosome_seq_parts = []


					#Every sequence line belonging to current chromosome is stored
					else: 
						if extract_info:
							chromosome_seq_parts.append(line.strip())


				#For the last iteration (the last landmark/chromosome identifier)
				#Only extract from nuclear genes
				print("Last Landmark reached.", flush = True)
				if extract_info:

					#Initialize on new for every chromosome
					transcripts_in_chromosome = []
					chromosome_seq = ''.join(chromosome_seq_parts)

					#Extract all transcripts on currently stored chromosome
					for transcript_id, transcript_info in annotations_dict.items():
						if 'chrom' in transcript_info and transcript_info['chrom'] == chrom_tag:
							transcripts_in_chromosome.append(transcript_id)


					#Loop over last transcript seperately to extract information individually
					for i in range(len(transcripts_in_chromosome)):

						counter += 1

						#Extract sample data from transcript
						TIS_information, \
						cds_ends_correct, \
						cds_ends_wrong, \
						multiple_3_correct, \
						multiple_3_wrong, \
						stop_codon_in_cds, \
						genomic_ATG_coord_correct, \
						genomic_ATG_coord_false = self.extract_strand_information(annotations_dict = annotations_dict, 
																				  transcript_id = transcripts_in_chromosome[i], 
																				  chromosome_seq = chromosome_seq, 
																				  TIS_information = TIS_information,
																				  cds_ends_correct = cds_ends_correct,
																				  cds_ends_wrong = cds_ends_wrong,
																				  multiple_3_correct = multiple_3_correct,
																				  multiple_3_wrong = multiple_3_wrong,
																				  stop_codon_in_cds = stop_codon_in_cds,
																				  gene_TIS_positions_dict = gene_TIS_positions_dict,
																				  genomic_ATG_coord_correct = genomic_ATG_coord_correct,
																				  genomic_ATG_coord_false = genomic_ATG_coord_false)
						if counter % 2000 == 0:
							print("Processed ", counter, "/", transcripts_no, "transcripts in species ", self.species, flush = True)

				#Create column with start codon context sequence
				TIS_information['TIS_context'] = TIS_information.apply(
							lambda row: row['Sequence'][row['TIS_position']-10:row['TIS_position']+13], 
							axis=1)
				#Create column with genomic start position of TIS ATG 
				TIS_information['ATG_genomic_position_start'] = TIS_information.apply(
							lambda row: row['ATG_genomic_position'][0], 
							axis=1)
				
				#Remove transcript variants with same TIS; if RefSeq-annotated sequences are available, prioritize keeping those
				priority_map = {'BestRefSeq': 1, 'RefSeq': 2, 'Gnomon': 3}
				TIS_information['annotation_priority'] = TIS_information['annotation_source'].map(priority_map)
				TIS_information_sorted = TIS_information.sort_values(
					by=['gene', 'ATG_genomic_position_start', 'annotation_priority'],
					ascending=[True, True, True])

				#Drop all dupicates of same gene and with same genomic ATG TIS position
				TIS_information_cleaned = TIS_information_sorted.drop_duplicates(subset=["gene", "ATG_genomic_position_start"])
				TIS_information_cleaned = TIS_information_cleaned.drop(["ATG_genomic_position_start", "annotation_priority"], axis = 1)

				#Save cleaned dataset to CSV
				TIS_information_cleaned.to_csv(TRANSCRIPTS_OUT_DIR / f"mRNA_transcripts_{self.species}.csv.gz", index=False, compression="gzip")

		except FileNotFoundError:
			print(f"Error: The genomic fasta file for {self.species} was not found.", flush = True)

		except PermissionError:
			print(f"Error: Permission denied to access the {self.species} genomic fasta file.", flush = True)

		except Exception as error:
			exc_type, exc_obj, exc_tb = sys.exc_info()
			line_number = exc_tb.tb_lineno
			print(f"An unexpected error occurred while processing the species {self.species} genomic fasta file: {error}", flush=True)
			print(f"Error occurred at line: {line_number}", flush=True)
			
			# For more detailed traceback information:
			print("Full traceback:", flush=True)
			traceback.print_exc()

def process_species(species):
	extractor = ExtractSequences(species)
	extractor.process_and_extract_sequences()

def main():
	"""
	Run pipeline for several species
	"""

	# Extract dict with species and belonging group
	# Read the CSV file into a DataFrame
	df_species = pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")
	species_list = list(df_species["Species"])
	
	"""
	# run lines if running non-parallel for testsc
	for species in species_list:
		print(species, flush = True)
		process_species(species)

	"""	
	# Create a multiprocessing Pool with the number of processes wanted to run concurrently
	num_processes = multiprocessing.cpu_count() 
	print(num_processes)
	pool = multiprocessing.Pool(processes=num_processes)

	# Use multiprocessing to process species concurrently
	for species in species_list:
		print(species)
		pool.apply_async(process_species, args=(species,))

	# Close the pool and wait for all processes to finish
	pool.close()
	pool.join()

if __name__ == "__main__":
	main()

