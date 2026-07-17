"""Shared input and background helpers for the TIS position analyses.

Upstream positions use the non-coding upstream background. Downstream positions
use codon-phase CDS nucleotide backgrounds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from codon_features import (
    SPECIES_GROUPS,
    parse_sequence_counts,
    read_probability_inputs,
    reconstruct_codon_counts,
)


NT_LEVELS = ["A", "T", "G", "C"]
UPSTREAM_POSITIONS = [-7, -6, -5, -4, -3, -2, -1]
DOWNSTREAM_POSITIONS = [4, 5, 6, 7]
POSITION_ORDER = UPSTREAM_POSITIONS + DOWNSTREAM_POSITIONS
FOCAL_POSITION_NT = [(-3, "R"), (4, "G"), (4, "T"), (5, "C"), (7, "A"), (7, "G")]
PSEUDO_EPS = 1e-12


def parse_position(value: object) -> int:
    """Parse a TIS context position from numeric or signed string input."""
    text = str(value).strip()
    if text.startswith("+"):
        text = text[1:]
    return int(text)


def format_position(position: int) -> str:
    """Format downstream positions with a plus sign."""
    return f"+{position}" if position > 0 else str(position)


def validate_count_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    """Validate that a count table has the required non-negative integer columns."""
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    count_cols = [col for col in required if col.endswith("_count")]
    for col in count_cols:
        if frame[col].isna().any():
            raise ValueError(f"{name} contains missing values in {col}")
        values = frame[col].to_numpy()
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values in {col}")
        if not np.all(values >= 0):
            raise ValueError(f"{name} contains negative values in {col}")
        if not np.all(np.equal(values, np.round(values))):
            raise ValueError(f"{name} contains non-integer values in {col}")


def read_position_counts(path: Path) -> pd.DataFrame:
    """Read per-species nucleotide counts for TIS context positions."""
    frame = pd.read_csv(path)
    required = {"species", "position", "A_count", "T_count", "G_count", "C_count"}
    validate_count_columns(frame, required, path.name)
    frame = frame.copy()
    frame["position"] = frame["position"].map(parse_position)
    frame[["A_count", "T_count", "G_count", "C_count"]] = frame[
        ["A_count", "T_count", "G_count", "C_count"]
    ].astype(int)
    if frame.duplicated(["species", "position"]).any():
        dupes = frame.loc[frame.duplicated(["species", "position"]), ["species", "position"]]
        raise ValueError(
            f"Duplicated species-position rows in {path}: {dupes.head().to_dict('records')}"
        )
    return frame


def read_upstream_background_counts(path: Path) -> pd.DataFrame:
    """Read per-species upstream background nucleotide counts."""
    frame = pd.read_csv(path)
    required = {"species", "A_count", "T_count", "G_count", "C_count"}
    validate_count_columns(frame, required, path.name)
    frame = frame.copy()
    frame[["A_count", "T_count", "G_count", "C_count"]] = frame[
        ["A_count", "T_count", "G_count", "C_count"]
    ].astype(int)
    if frame["species"].duplicated().any():
        dupes = frame.loc[frame["species"].duplicated(), "species"].tolist()
        raise ValueError(f"Duplicated species rows in {path}: {dupes[:5]}")
    return frame.set_index("species")


def validate_probability_table(frame: pd.DataFrame, name: str) -> None:
    """Check that each row of a probability table is finite, non-negative, and sums to one."""
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError(f"{name} contains non-finite values")
    if (frame.to_numpy() < 0).any():
        raise ValueError(f"{name} contains negative values")
    row_sums = frame.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        bad = row_sums.loc[~np.isclose(row_sums, 1.0, atol=1e-8)]
        raise ValueError(f"{name} rows do not sum to 1: {bad.head().to_dict()}")


def coding_phase_backgrounds(cds_codon_usage: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Collapse CDS codon usage to nucleotide backgrounds for codon phases 1, 2, and 3."""
    validate_probability_table(cds_codon_usage, "O_codonCDS.csv")
    out: dict[int, pd.DataFrame] = {}
    for phase in [1, 2, 3]:
        pos = phase - 1
        bg = pd.DataFrame(
            {
                nt: cds_codon_usage[
                    [codon for codon in cds_codon_usage.columns if codon[pos] == nt]
                ].sum(axis=1)
                for nt in NT_LEVELS
            }
        )
        out[phase] = bg
    return out


def reconstruct_codon2_position_counts(
    data_dir: Path, sequence_counts_tex: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct +4, +5, and +6 nucleotide counts from codon-2 counts."""
    observed_codon2, _ = read_probability_inputs(data_dir)
    sequence_counts = parse_sequence_counts(sequence_counts_tex)
    codon_counts, validation = reconstruct_codon_counts(observed_codon2, sequence_counts)
    rows = []
    for species, counts in codon_counts.iterrows():
        for position, codon_index in [(4, 0), (5, 1), (6, 2)]:
            row = {"species": species, "position": position}
            for nt in NT_LEVELS:
                row[f"{nt}_count"] = int(
                    counts[
                        [codon for codon in codon_counts.columns if codon[codon_index] == nt]
                    ].sum()
                )
            rows.append(row)
    return pd.DataFrame(rows), validation


def build_validation(
    position_counts: pd.DataFrame,
    upstream_bg: pd.DataFrame,
    codon2_position_counts: pd.DataFrame,
    sequence_counts: pd.Series,
    cds_backgrounds: dict[int, pd.DataFrame],
) -> pd.DataFrame:
    """Validate that count tables, metadata, and backgrounds use matching species and totals."""
    rows = []

    def add(check: str, status: str, detail: str) -> None:
        rows.append({"check": check, "status": status, "detail": detail})

    input_species = set(position_counts["species"])
    bg_species = set(upstream_bg.index)
    codon2_species = set(codon2_position_counts["species"])
    table_species = set(sequence_counts.index)
    add(
        "position_species_match_table",
        "ok" if input_species == table_species else "fail",
        f"{len(input_species)} position species; {len(table_species)} table species",
    )
    add(
        "background_species_match_table",
        "ok" if bg_species == table_species else "fail",
        f"{len(bg_species)} background species; {len(table_species)} table species",
    )
    add(
        "codon2_species_match_table",
        "ok" if codon2_species == table_species else "fail",
        f"{len(codon2_species)} codon2 species; {len(table_species)} table species",
    )

    observed_positions = sorted(position_counts["position"].unique())
    required_from_file = UPSTREAM_POSITIONS + [7]
    missing_positions = sorted(set(required_from_file).difference(observed_positions))
    add(
        "required_file_positions_present",
        "ok" if not missing_positions else "fail",
        ", ".join(map(str, missing_positions)),
    )

    count_cols = [f"{nt}_count" for nt in NT_LEVELS]
    pos_totals = position_counts.copy()
    pos_totals["N"] = pos_totals[count_cols].sum(axis=1)
    wide = pos_totals.pivot(index="species", columns="position", values="N")
    comparable_positions = [pos for pos in required_from_file if pos in wide.columns]
    same_within_species = (
        wide[comparable_positions].min(axis=1).eq(wide[comparable_positions].max(axis=1)).all()
    )
    add(
        "position_totals_same_within_species",
        "ok" if same_within_species else "warning",
        str(bool(same_within_species)),
    )
    seq = sequence_counts.loc[wide.index]
    matches_table = wide[comparable_positions].eq(seq, axis=0).all(axis=1).all()
    add(
        "position_totals_match_table_counts",
        "ok" if matches_table else "warning",
        str(bool(matches_table)),
    )

    bg_totals = upstream_bg[count_cols].sum(axis=1)
    add(
        "upstream_background_positive",
        "ok" if bool((bg_totals > 0).all()) else "fail",
        f"min={int(bg_totals.min())}",
    )
    add(
        "upstream_background_multiple_of_300",
        "ok" if bool((bg_totals % 300 == 0).all()) else "warning",
        f"unique remainders={sorted((bg_totals % 300).unique().tolist())}",
    )

    for phase, bg in cds_backgrounds.items():
        row_sums = bg.sum(axis=1)
        add(
            f"coding_phase_{phase}_background_sums_to_1",
            "ok" if np.allclose(row_sums, 1.0, atol=1e-8) else "fail",
            f"min={row_sums.min():.6g}; max={row_sums.max():.6g}",
        )
        add(
            f"coding_phase_{phase}_background_positive",
            "ok" if bool((bg > 0).all().all()) else "fail",
            f"min={bg.min().min():.6g}",
        )

    optional_positions = sorted(set([4, 5, 6]).intersection(observed_positions))
    if optional_positions:
        merged = position_counts.loc[position_counts["position"].isin(optional_positions)].merge(
            codon2_position_counts,
            on=["species", "position"],
            suffixes=("_file", "_codon2"),
        )
        diffs = []
        for nt in NT_LEVELS:
            diffs.append((merged[f"{nt}_count_file"] - merged[f"{nt}_count_codon2"]).abs().max())
        max_diff = max(diffs) if diffs else 0
        add(
            "optional_downstream_counts_match_codon2",
            "ok" if max_diff == 0 else "fail",
            f"max_abs_diff={max_diff}",
        )
    else:
        add(
            "optional_downstream_counts_match_codon2",
            "not_applicable",
            "+4/+5/+6 not supplied in position-count file; reconstructed from codon2 counts",
        )

    return pd.DataFrame(rows)


def assemble_model_table(
    position_counts: pd.DataFrame,
    upstream_bg: pd.DataFrame,
    codon2_position_counts: pd.DataFrame,
    cds_backgrounds: dict[int, pd.DataFrame],
    species: list[str],
) -> pd.DataFrame:
    """Combine counts and background probabilities into the table used by the TIS model."""
    count_cols = [f"{nt}_count" for nt in NT_LEVELS]
    upstream_and_plus7 = position_counts.loc[
        position_counts["position"].isin(UPSTREAM_POSITIONS + [7])
    ].copy()
    downstream = codon2_position_counts.loc[
        codon2_position_counts["position"].isin([4, 5, 6])
    ].copy()
    counts = pd.concat([upstream_and_plus7, downstream], ignore_index=True)
    counts = counts.loc[counts["position"].isin(POSITION_ORDER)].copy()
    counts["position"] = pd.Categorical(counts["position"], categories=POSITION_ORDER, ordered=True)
    counts = counts.sort_values(["species", "position"]).reset_index(drop=True)
    counts["N"] = counts[count_cols].sum(axis=1)

    upstream_probs = upstream_bg[count_cols].div(upstream_bg[count_cols].sum(axis=1), axis=0)
    upstream_probs.columns = NT_LEVELS

    bg_rows = []
    for _, row in counts.iterrows():
        species_name = row["species"]
        position = int(row["position"])
        if position < 0:
            bg = upstream_probs.loc[species_name]
            context = "noncoding_upstream_300nt"
        else:
            phase = ((position - 4) % 3) + 1
            bg = cds_backgrounds[phase].loc[species_name]
            context = f"cds_codon_position_{phase}"
        bg_rows.append(
            {
                "background_context": context,
                **{f"b_{nt}": float(bg[nt]) for nt in NT_LEVELS},
            }
        )
    bg_frame = pd.DataFrame(bg_rows)
    out = pd.concat([counts.reset_index(drop=True), bg_frame], axis=1)
    out["group"] = out["species"].map(SPECIES_GROUPS)
    if out["group"].isna().any():
        missing = sorted(out.loc[out["group"].isna(), "species"].unique())
        raise ValueError(f"Missing group assignments for species: {missing}")
    out["position_label"] = out["position"].astype(int).map(format_position)
    out["species"] = pd.Categorical(out["species"], categories=species, ordered=True)
    out["position"] = out["position"].astype(int)
    out = out.sort_values(["species", "position"]).reset_index(drop=True)
    return out
