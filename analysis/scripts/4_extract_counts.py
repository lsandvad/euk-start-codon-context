import pandas as pd
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SPECIES_INFO_DIR = PROJECT_ROOT / "data" / "raw" / "species_information"
TRANSCRIPTS_DIR = PROJECT_ROOT / "data" / "processed" / "transcripts"
COUNTS_DIR = PROJECT_ROOT / "data" / "processed" / "counts"

# Kozak positions of interest and their offsets from TIS_position
# Convention: A of ATG = +1, so +7 = TIS_position + 6
POSITIONS = {
    -7: -7, -6: -6, -5: -5, -4: -4,
    -3: -3, -2: -2, -1: -1,
     7:  6,
}


def extract_counts_for_species(species):
    """
    For a given species, returns:
      - pos_counts: dict mapping kozak_position -> {'A':int, 'T':int, 'G':int, 'C':int}
      - bg_counts:  dict {'A':int, 'T':int, 'G':int, 'C':int} from 300 nt upstream region
    """
    pos_counts = {pos: {'A': 0, 'T': 0, 'G': 0, 'C': 0} for pos in POSITIONS}
    bg_counts = {'A': 0, 'T': 0, 'G': 0, 'C': 0}

    df = pd.read_csv(
        TRANSCRIPTS_DIR / f"mRNA_transcripts_{species}.csv.gz",
        compression='gzip'
    )

    for _, row in df.iterrows():
        mrna = row["Sequence"]
        tis = int(row["TIS_position"])

        assert "N" not in mrna, "Error: sequence contains unknown nucleotides."
        assert mrna[tis:tis + 3] == "ATG", "Error: TIS wrongly extracted."

        utr_len = row["5_UTR_length_annotated"]
        if utr_len >= 7 or pd.isna(utr_len):
            for kozak_pos, offset in POSITIONS.items():
                nt = mrna[tis + offset]
                pos_counts[kozak_pos][nt] += 1

        for nt in ['A', 'T', 'G', 'C']:
            bg_counts[nt] += mrna[tis - 300:tis].count(nt)

    return pos_counts, bg_counts


def __main__():
    species_list = list(
        pd.read_csv(
            SPECIES_INFO_DIR / "species_groups.csv",
            delimiter=";"
        )["Species"]
    )

    tis_rows = []
    bg_rows = []

    for species in tqdm(species_list, desc="Extracting counts for species..."):
        try:
            pos_counts, bg_counts = extract_counts_for_species(species)

            totals = {pos: sum(counts.values()) for pos, counts in pos_counts.items()}
            assert len(set(totals.values())) == 1, (
                f"{species}: unequal position totals: {totals}"
            )

            for kozak_pos, counts in pos_counts.items():
                tis_rows.append({
                    "species":  species,
                    "position": kozak_pos,
                    "A_count":  counts['A'],
                    "T_count":  counts['T'],
                    "G_count":  counts['G'],
                    "C_count":  counts['C'],
                })

            bg_rows.append({
                "species": species,
                "A_count": bg_counts['A'],
                "T_count": bg_counts['T'],
                "G_count": bg_counts['G'],
                "C_count": bg_counts['C'],
            })

        except FileNotFoundError:
            print(f"  Skipping {species}: data file not found.")
        except Exception as e:
            print(f"  Error processing {species}: {e}")

    pd.DataFrame(tis_rows).to_csv(
        COUNTS_DIR / "tis_position_counts.csv", index=False
    )
    pd.DataFrame(bg_rows).to_csv(
        COUNTS_DIR / "upstream_background_counts.csv", index=False
    )

if __name__ == "__main__":
    COUNTS_DIR.mkdir(parents=True, exist_ok=True)
    __main__()
