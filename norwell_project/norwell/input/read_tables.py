from pathlib import Path

import pandas as pd
import yaml


def read_csv(path: Path) -> pd.DataFrame:
    """
    Load a CSV file and return a DataFrame.
    """
    return pd.read_csv(path)


def load_ranges(path: Path) -> dict:
    """
    Load a petrophysical_ranges.yaml file and return the parsed dict.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)


def load_categories(path: Path) -> list:
    """
    Load a lithology_categories.yaml or environment_categories.yaml file.

    Returns a list of dicts with keys 'label' and 'keywords'.
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    return raw.get("categories", [])


def normalise_by_keywords(value: "str | None", categories: list) -> "str | None":
    """
    Map a raw verbose string to a canonical category label using keyword matching.

    Iterates through categories in order; returns the label of the first category
    whose keywords appear (case-insensitive) in the value. Returns the original
    value unchanged if no category matches.
    """
    if not value or not isinstance(value, str):
        return value
    lower = value.lower()
    for cat in categories:
        for kw in cat.get("keywords", []):
            if kw.lower() in lower:
                return cat["label"]
    return value


def load_aliases(path: Path) -> dict:
    """
    Load a curve_aliases.yaml file and return a mnemonic → standard name dict.

    The YAML maps standard names to lists of LAS mnemonics, e.g.:
        permeability_mD:
          - PERM
          - KLOGH

    This function inverts that to {PERM: permeability_mD, KLOGH: permeability_mD, ...}
    preserving order (first alias listed has priority when multiple match).
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    # Backward-compatibility: consolidate legacy KH standard name into
    # permeability_mD so downstream processing uses a single permeability field.
    if "kh_mDm" in raw:
        raw.setdefault("permeability_mD", [])
        raw["permeability_mD"] = list(raw["permeability_mD"]) + list(raw["kh_mDm"])
        del raw["kh_mDm"]

    aliases = {}
    for standard_name, mnemonics in raw.items():
        for mnem in mnemonics:
            if mnem not in aliases:
                aliases[mnem] = standard_name
    return aliases
