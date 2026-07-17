"""Codon constants, processed-input readers, and codon-2 feature helpers."""

from __future__ import annotations

import re
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd


PSEUDOCOUNT = 1e-9
ROW_SUM_ATOL = 1e-8
NT_LEVELS = ["A", "C", "G", "T"]
AA_LEVELS = [
    "A",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "K",
    "L",
    "M",
    "N",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "V",
    "W",
    "Y",
]
NME_COMPAT = ["A", "G", "C", "S", "T", "P", "V"]
NME_INCOMPAT_WITH_MET = ["D", "E", "K", "R", "N", "Q", "H", "F", "Y", "W", "L", "I", "M"]
XCG_CODONS = ["ACG", "CCG", "GCG", "TCG"]

CODON_TO_AA = {
    "TTT": "F",
    "TTC": "F",
    "TTA": "L",
    "TTG": "L",
    "TCT": "S",
    "TCC": "S",
    "TCA": "S",
    "TCG": "S",
    "TAT": "Y",
    "TAC": "Y",
    "TGT": "C",
    "TGC": "C",
    "TGG": "W",
    "CTT": "L",
    "CTC": "L",
    "CTA": "L",
    "CTG": "L",
    "CCT": "P",
    "CCC": "P",
    "CCA": "P",
    "CCG": "P",
    "CAT": "H",
    "CAC": "H",
    "CAA": "Q",
    "CAG": "Q",
    "CGT": "R",
    "CGC": "R",
    "CGA": "R",
    "CGG": "R",
    "ATT": "I",
    "ATC": "I",
    "ATA": "I",
    "ATG": "M",
    "ACT": "T",
    "ACC": "T",
    "ACA": "T",
    "ACG": "T",
    "AAT": "N",
    "AAC": "N",
    "AAA": "K",
    "AAG": "K",
    "AGT": "S",
    "AGC": "S",
    "AGA": "R",
    "AGG": "R",
    "GTT": "V",
    "GTC": "V",
    "GTA": "V",
    "GTG": "V",
    "GCT": "A",
    "GCC": "A",
    "GCA": "A",
    "GCG": "A",
    "GAT": "D",
    "GAC": "D",
    "GAA": "E",
    "GAG": "E",
    "GGT": "G",
    "GGC": "G",
    "GGA": "G",
    "GGG": "G",
}

SPECIES_GROUPS = {
    "bos_taurus": "Vertebrates",
    "canis_lupus_familiaris": "Vertebrates",
    "equus_caballus": "Vertebrates",
    "gorilla_gorilla": "Vertebrates",
    "homo_sapiens": "Vertebrates",
    "mus_musculus": "Vertebrates",
    "oryctolagus_cuniculus": "Vertebrates",
    "ovis_aries": "Vertebrates",
    "pan_troglodytes": "Vertebrates",
    "rattus_norvegicus": "Vertebrates",
    "sus_scrofa": "Vertebrates",
    "columba_livia": "Vertebrates",
    "gallus_gallus": "Vertebrates",
    "taeniopygia_guttata": "Vertebrates",
    "alligator_mississippiensis": "Vertebrates",
    "anolis_carolinensis": "Vertebrates",
    "danio_rerio": "Vertebrates",
    "oreochromis_niloticus": "Vertebrates",
    "oryzias_latipes": "Vertebrates",
    "xenopus_laevis": "Vertebrates",
    "anopheles_gambiae": "Other animals",
    "apis_mellifera": "Other animals",
    "daphnia_carinata": "Other animals",
    "drosophila_melanogaster": "Other animals",
    "manduca_sexta": "Other animals",
    "tribolium_castaneum": "Other animals",
    "caenorhabditis_elegans": "Other animals",
    "strongylocentrotus_purpuratus": "Other animals",
    "trichoplax_adhaerens": "Other animals",
    "brachypodium_distachyon": "Monocots",
    "hordeum_vulgare": "Monocots",
    "oryza_sativa": "Monocots",
    "phoenix_dactylifera": "Monocots",
    "setaria_viridis": "Monocots",
    "triticum_aestivum": "Monocots",
    "zea_mays": "Monocots",
    "arabidopsis_thaliana": "Dicots",
    "glycine_max": "Dicots",
    "lotus_japonicus": "Dicots",
    "medicago_truncatula": "Dicots",
    "nicotiana_tabacum": "Dicots",
    "solanum_lycopersicum": "Dicots",
    "selaginella_moellendorffii": "Lycophyte",
    "aspergillus_nidulans": "Fungi",
    "neurospora_crassa": "Fungi",
    "saccharomyces_cerevisiae": "Fungi",
    "schizosaccharomyces_pombe": "Fungi",
    "coprinopsis_cinerea": "Fungi",
    "cryptococcus_neoformans": "Fungi",
    "schizophyllum_commune": "Fungi",
    "ustilago_maydis": "Fungi",
    "rhizophagus_irregularis": "Fungi",
    "dictyostelium_discoideum": "Protists/other",
    "entamoeba_histolytica": "Protists/other",
    "giardia_intestinalis": "Protists/other",
    "leishmania_donovani": "Protists/other",
    "trypanosoma_brucei": "Protists/other",
    "eimeria_maxima": "Protists/other",
    "plasmodium_falciparum": "Protists/other",
    "toxoplasma_gondii": "Protists/other",
}

GROUP_ORDER = [
    "Vertebrates",
    "Other animals",
    "Fungi",
    "Monocots",
    "Dicots",
    "Lycophyte",
    "Protists/other",
]


def validate_probability_frame(name: str, frame: pd.DataFrame) -> None:
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{name} contains non-finite values")
    if (frame.to_numpy() < 0).any():
        raise ValueError(f"{name} contains negative probabilities")
    row_sums = frame.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=ROW_SUM_ATOL):
        bad = row_sums.loc[~np.isclose(row_sums, 1.0, atol=ROW_SUM_ATOL)]
        raise ValueError(f"{name} has rows that do not sum to 1: {bad.head().to_dict()}")


def smooth_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    smoothed = frame.astype(float) + PSEUDOCOUNT
    return smoothed.div(smoothed.sum(axis=1), axis=0)


def read_probability_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Read codon-2 probability tables.

    The observed codon-2 table is required. The legacy expected table is kept as
    an optional compatibility check when present, but the GitHub bundle does not
    require it.
    """
    observed = pd.read_csv(data_dir / "O_codon2.csv", index_col=0)
    validate_probability_frame("O_codon2.csv", observed)
    expected_path = data_dir / "E_codon_Exp2_3.csv"
    if not expected_path.exists():
        return observed, None
    expected = pd.read_csv(expected_path, index_col=0)
    validate_probability_frame("E_codon_Exp2_3.csv", expected)
    if not observed.index.equals(expected.index):
        raise ValueError("Species order differs between O_codon2.csv and E_codon_Exp2_3.csv")
    if not observed.columns.equals(expected.columns):
        raise ValueError("Codon columns differ between O_codon2.csv and E_codon_Exp2_3.csv")
    if len(observed.columns) != 61:
        raise ValueError(f"Expected 61 sense codons, found {len(observed.columns)}")
    missing = sorted(set(observed.columns).difference(CODON_TO_AA))
    if missing:
        raise ValueError(f"Missing genetic-code mapping for codons: {missing}")
    return observed, expected


def species_key(name: str) -> str:
    key = name.lower().strip().replace(" ", "_")
    if key == "canis_lupus":
        return "canis_lupus_familiaris"
    return key


def parse_sequence_counts(sequence_count_path: Path) -> pd.Series:
    """Read per-species TIS counts from a processed CSV/TSV or legacy TeX table."""
    if sequence_count_path.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if sequence_count_path.suffix.lower() == ".tsv" else ","
        table = pd.read_csv(sequence_count_path, sep=sep)
        lower_to_original = {col.lower(): col for col in table.columns}
        species_col = next(
            (
                lower_to_original[name]
                for name in ("species", "species_id", "taxon")
                if name in lower_to_original
            ),
            None,
        )
        count_col = next(
            (
                lower_to_original[name]
                for name in (
                    "n_tis",
                    "sequence_count",
                    "sequence count",
                    "tis_count",
                    "n_sequences",
                )
                if name in lower_to_original
            ),
            None,
        )
        if species_col is None or count_col is None:
            raise ValueError(
                f"{sequence_count_path} must contain a species column and one of "
                "n_tis, sequence_count, tis_count, or n_sequences."
            )
        counts = pd.Series(
            table[count_col].astype(int).to_numpy(),
            index=table[species_col].map(species_key),
            name="n_tis",
        )
        counts.index.name = "Species"
        if len(counts) != 60:
            raise ValueError(
                f"Expected 60 sequence-count rows in {sequence_count_path}, found {len(counts)}"
            )
        return counts

    text = sequence_count_path.read_text()
    rows: list[tuple[str, int]] = []
    for line in text.splitlines():
        match = re.search(r"\\textit\{([^}]+)\}\s*&.*&\s*(\d+)\s*\\\\", line)
        if match:
            rows.append((species_key(match.group(1)), int(match.group(2))))
    if len(rows) != 60:
        raise ValueError(
            f"Expected 60 sequence-count rows in {sequence_count_path}, found {len(rows)}"
        )
    counts = pd.Series(dict(rows), name="n_tis")
    counts.index.name = "Species"
    return counts


def reconstruct_codon_counts(
    observed: pd.DataFrame, sequence_counts: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = sorted(set(observed.index).difference(sequence_counts.index))
    if missing:
        raise ValueError(f"Missing sequence counts for species: {missing}")
    sequence_counts = sequence_counts.loc[observed.index]
    raw_counts = observed.mul(sequence_counts, axis=0)
    rounded = raw_counts.round().astype(int)
    max_rounding_error = (raw_counts - rounded).abs().max(axis=1)
    if (max_rounding_error > 1e-6).any():
        bad = max_rounding_error.loc[max_rounding_error > 1e-6]
        raise ValueError(
            f"Codon frequencies do not reconstruct integer counts: {bad.head().to_dict()}"
        )
    row_sums = rounded.sum(axis=1)
    if not row_sums.equals(sequence_counts.astype(int)):
        diff = row_sums - sequence_counts.astype(int)
        raise ValueError(
            f"Reconstructed codon counts do not sum to sequence counts: {diff[diff != 0].to_dict()}"
        )
    validation = pd.DataFrame(
        {
            "n_tis": sequence_counts.astype(int),
            "reconstructed_sum": row_sums,
            "max_rounding_error": max_rounding_error,
        }
    )
    validation.index.name = "Species"
    return rounded, validation


def codon_feature_table(codons: list[str]) -> pd.DataFrame:
    features = pd.DataFrame({"codon": codons})
    features["n4"] = features["codon"].str[0]
    features["n5"] = features["codon"].str[1]
    features["n6"] = features["codon"].str[2]
    features["aa"] = features["codon"].map(CODON_TO_AA)
    features["is_xcg"] = features["codon"].isin(XCG_CODONS).astype(float)
    if features["aa"].isna().any():
        raise ValueError("Incomplete codon-to-amino-acid mapping")
    for col, levels in [("n4", NT_LEVELS), ("n5", NT_LEVELS), ("n6", NT_LEVELS), ("aa", AA_LEVELS)]:
        if sorted(features[col].unique()) != sorted(levels):
            raise ValueError(f"Unexpected levels for {col}: {sorted(features[col].unique())}")
    return features


def one_hot(values: pd.Series, levels: list[str]) -> np.ndarray:
    return np.column_stack([(values == level).astype(float).to_numpy() for level in levels])


def posterior_array(idata: az.InferenceData, var_name: str) -> np.ndarray:
    da = idata.posterior[var_name].stack(sample=("chain", "draw"))
    remaining_dims = [dim for dim in da.dims if dim != "sample"]
    return da.transpose("sample", *remaining_dims).to_numpy()
