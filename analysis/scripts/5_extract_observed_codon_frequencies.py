import gzip
import itertools
import pandas as pd
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "raw" / "species_information"
ALIGNMENTS_DIR = PROJECT_ROOT / "data" / "processed" / "local_start_codon_context" / "alignments"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "processed" / "transcripts"
CODON2_DIR = PROJECT_ROOT / "data" / "processed" / "codon2_analysis"

STOP_CODONS = {"TAA", "TAG", "TGA"}
ALL_CODONS = [
    ''.join(c) for c in itertools.product("ATGC", repeat=3)
    if ''.join(c) not in STOP_CODONS
]


def calculate_codon2_frequencies(species):
    """
    Observed codon frequencies of the codon immediately following the TIS ATG (codon 2),
    read from the alignment file produced by extract_local_context_info.py.

    Returns:
        dict: codon -> fraction
    """
    counts = {codon: 0 for codon in ALL_CODONS}

    with open(ALIGNMENTS_DIR / f"{species}.txt") as f:
        for line in f:
            counts[line[10:13]] += 1

    total = sum(counts.values())
    return {codon: count / total for codon, count in counts.items()}


def calculate_cds_codon_frequencies(species):
    """
    Observed codon frequencies across all coding sequences (excluding start and stop codons),
    read from the transcript CSV produced by extract_mRNA.py.

    Returns:
        observed (dict): codon -> fraction
    """
    counts = {codon: 0 for codon in ALL_CODONS}

    with gzip.open(TRANSCRIPTS_DIR / f"mRNA_transcripts_{species}.csv.gz", "rt") as f:
        f.readline()
        for line in f:
            parts = line.split(",")
            seq = parts[0]
            tis = int(parts[1])
            stop = int(parts[2])

            orf = seq[tis:stop]
            cds = orf[3:-3]  # strip start and stop codon

            assert orf.startswith("ATG")
            assert orf[-3:] in STOP_CODONS

            for i in range(len(cds) // 3):
                codon = cds[i * 3:i * 3 + 3]
                assert codon not in STOP_CODONS
                counts[codon] += 1

    total = sum(counts.values())
    return {codon: count / total for codon, count in counts.items()}


def main():
    CODON2_DIR.mkdir(parents=True, exist_ok=True)

    species_list = list(
        pd.read_csv(SPECIES_INFO_DIR / "species_groups.csv", delimiter=";")["Species"]
    )

    codon2_all = {}
    cds_all = {}

    for species in tqdm(species_list, desc="Extracting codon frequencies for species..."):
        codon2_all[species] = calculate_codon2_frequencies(species)
        cds_all[species] = calculate_cds_codon_frequencies(species)

    pd.DataFrame.from_dict(codon2_all, orient="index").to_csv(
        CODON2_DIR / "O_codon2.csv", index_label="Species"
    )
    pd.DataFrame.from_dict(cds_all, orient="index").to_csv(
        CODON2_DIR / "O_codonCDS.csv", index_label="Species"
    )


if __name__ == "__main__":
    main()
