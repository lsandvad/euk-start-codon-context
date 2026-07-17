"""Tree helpers built on phylotreelib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import phylotreelib


def read_newick_tree(path: Path) -> phylotreelib.Tree:
    """Read a Newick tree file as a phylotreelib Tree."""
    return phylotreelib.Tree.from_string(path.read_text(), format="newick")


def list_tips(tree: phylotreelib.Tree) -> list[str]:
    """Return tree tip labels in phylotreelib's sorted leaf order."""
    return tree.leaflist()


def phylogenetic_correlation(tree: phylotreelib.Tree, tips: list[str]) -> np.ndarray:
    """Build a Brownian-motion phylogenetic correlation matrix for selected tips."""
    tree_tips = set(list_tips(tree))
    missing = sorted(set(tips).difference(tree_tips))
    if missing:
        raise ValueError(f"Mapped tips missing from tree: {missing}")

    rootdist = tree.rootdist
    depths = np.asarray([rootdist[tip] for tip in tips], dtype=float)
    if np.any(depths <= 0) or not np.all(np.isfinite(depths)):
        raise ValueError("Tree tip depths must be positive and finite")

    cov = np.zeros((len(tips), len(tips)), dtype=float)
    for i, tip_i in enumerate(tips):
        for j in range(i, len(tips)):
            shared_ancestor = tree.find_mrca({tip_i, tips[j]})
            cov[i, j] = rootdist[shared_ancestor]
            cov[j, i] = cov[i, j]

    corr = cov / np.sqrt(np.outer(depths, depths))
    corr = (corr + corr.T) / 2.0
    np.fill_diagonal(corr, 1.0)

    eig_min = np.linalg.eigvalsh(corr).min()
    if eig_min < 1e-8:
        corr = corr + np.eye(len(tips)) * (1e-8 - eig_min)
        corr = corr / np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    return corr


def apply_tip_map(effects: pd.DataFrame, tip_map_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply optional species-to-tree-tip substitutions."""
    out = effects.copy()
    out["tree_tip"] = out["Species"]
    out["substitution_note"] = ""
    substitutions = pd.DataFrame(columns=["Species", "tree_tip", "substitution_note"])
    if not tip_map_path.exists():
        return out, substitutions

    tip_map = pd.read_csv(tip_map_path)
    required = {"effect_species", "tree_tip"}
    missing = required.difference(tip_map.columns)
    if missing:
        raise ValueError(f"Tip map is missing required columns: {sorted(missing)}")
    if "substitution_note" not in tip_map.columns:
        tip_map["substitution_note"] = ""
    if tip_map["effect_species"].duplicated().any():
        dupes = sorted(
            tip_map.loc[tip_map["effect_species"].duplicated(), "effect_species"].unique()
        )
        raise ValueError(f"Duplicated effect_species values in tip map: {dupes}")

    merged = out.merge(
        tip_map[["effect_species", "tree_tip", "substitution_note"]],
        how="left",
        left_on="Species",
        right_on="effect_species",
        suffixes=("", "_mapped"),
    )
    mapped = merged["tree_tip_mapped"].notna()
    out.loc[mapped, "tree_tip"] = merged.loc[mapped, "tree_tip_mapped"].to_numpy()
    out.loc[mapped, "substitution_note"] = (
        merged.loc[mapped, "substitution_note_mapped"].fillna("").to_numpy()
    )
    substitutions = out.loc[
        out["substitution_note"] != "",
        ["Species", "tree_tip", "substitution_note"],
    ].copy()
    if out["tree_tip"].duplicated().any():
        dupes = sorted(out.loc[out["tree_tip"].duplicated(), "tree_tip"].unique())
        raise ValueError(f"Multiple species map to the same tree tip: {dupes}")
    return out, substitutions


def mapped_phylogenetic_correlation(
    species: list[str],
    tree_path: Path,
    tip_map_path: Path,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Map analysis species to tree tips and return their phylogenetic correlation."""
    mapped, _substitutions = apply_tip_map(pd.DataFrame({"Species": species}), tip_map_path)
    tree = read_newick_tree(tree_path)
    return mapped, phylogenetic_correlation(tree, mapped["tree_tip"].tolist())
