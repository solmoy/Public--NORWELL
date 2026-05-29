"""
Cached data loaders for the norwell dashboard.

Adds the norwell_project root to sys.path so the norwell package is importable
regardless of where Streamlit is launched from.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path setup ──────────────────────────────────────────────────────────────
# utils/io.py lives at:  gui/dashboard/utils/io.py
#   parents[0] = utils/
#   parents[1] = gui/dashboard/
#   parents[2] = gui/
#   parents[3] = norwell_project/          ← project root (norwell package here)
#   parents[4] = DeaSol_playground/
_PROJECT_ROOT = Path(__file__).parents[3]
_PROCESSED    = Path(__file__).parents[4] / "norwell_data" / "processed"

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


# ── Field discovery ──────────────────────────────────────────────────────────

ALL_FIELDS = "All fields"
MASTER     = "Master (all NCS)"


def available_fields() -> list:
    """
    Return list of selectable fields.

    Prepends 'Master (all NCS)' when master_metadata.csv exists, and
    'All fields' when more than one per-field metadata.csv exists.
    A field is considered processed if processed/{field}/metadata.csv exists.
    """
    if not _PROCESSED.exists():
        return []
    fields = sorted(
        d.name for d in _PROCESSED.iterdir()
        if d.is_dir() and (d / "metadata.csv").exists()
    )
    if len(fields) > 1:
        fields = [ALL_FIELDS] + fields
    if (_PROCESSED / "master_metadata.csv").exists():
        fields = [MASTER] + fields
    return fields


# ── Loaders ─────────────────────────────────────────────────────────────────

# ── Fluid type classification ────────────────────────────────────────────────
# Only three canonical fluid types are used as analogues.
# Wells with ambiguous or mixed SODIR content (OIL/GAS, OIL/GAS/CONDENSATE,
# WATER, WATER/GAS, DRY, etc.) are excluded from the analogue pool entirely.
_FLUID_TYPE_MAP = {
    "OIL":             "OIL",
    "GAS":             "GAS",
    "GAS/CONDENSATE":  "GAS/CONDENSATE",
}


def _add_fluid_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive a fluid_type column from the SODIR content field and drop all wells
    that do not map to one of the three canonical fluid types.
    """
    df = df.copy()
    df["fluid_type"] = df["content"].map(_FLUID_TYPE_MAP)
    df = df[df["fluid_type"].notna()].reset_index(drop=True)
    return df


def _producing_well_names(field: str) -> set:
    """
    Return the set of well_names that have at least one production row.
    Reads only the well_name column to keep this fast.
    """
    if field == MASTER:
        extended_path = _PROCESSED / "master_production_monthly_extended.csv"
        path = extended_path if extended_path.exists() else _PROCESSED / "master_production_monthly.csv"
        if not path.exists():
            return set()
        return set(pd.read_csv(path, usecols=["well_name"])["well_name"].dropna())

    if field == ALL_FIELDS:
        names: set = set()
        for f in _PROCESSED.iterdir():
            path = f / "production_monthly.csv"
            if f.is_dir() and path.exists():
                names |= set(pd.read_csv(path, usecols=["well_name"])["well_name"].dropna())
        return names

    path = _PROCESSED / field / "production_monthly.csv"
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=["well_name"])["well_name"].dropna())


@st.cache_data
def load_metadata(field: str) -> pd.DataFrame:
    """
    Load well metadata for one field, all fields combined, or the master NCS file.
    A 'field' column is always present in the returned DataFrame.
    Wells with ambiguous fluid classification (OIL/GAS, WATER, etc.) are
    excluded; only OIL, GAS, and GAS/CONDENSATE wells are retained.
    Wells with no actual production rows are also excluded (QC filter).
    """
    if field == MASTER:
        path = _PROCESSED / "master_metadata.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"master_metadata.csv not found at {path}. "
                "Run:  python -m norwell.bin.run_pipeline --master"
            )
        df = _add_fluid_type(pd.read_csv(path))

    elif field == ALL_FIELDS:
        frames = []
        for f in _PROCESSED.iterdir():
            path = f / "metadata.csv"
            if f.is_dir() and path.exists():
                frame = pd.read_csv(path)
                frame["field"] = f.name
                frames.append(frame)
        if not frames:
            raise FileNotFoundError("No processed fields found.")
        df = _add_fluid_type(pd.concat(frames, ignore_index=True))

    else:
        path = _PROCESSED / field / "metadata.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"metadata.csv not found at {path}. "
                f"Run the pipeline first:  python -m norwell.bin.run_pipeline --field {field}"
            )
        frame = pd.read_csv(path)
        frame["field"] = field
        df = _add_fluid_type(frame)

    producing = _producing_well_names(field)
    if producing:
        df = df[df["well_name"].isin(producing)].reset_index(drop=True)
    return df


@st.cache_data
def load_production(field: str) -> pd.DataFrame:
    """
    Load monthly production for one field, all fields combined, or the full
    NCS master production file when MASTER is selected.
    Prefers the extended master file when available.
    A 'field' column is always present in the returned DataFrame.
    """
    if field == MASTER:
        extended_path = _PROCESSED / "master_production_monthly_extended.csv"
        path = extended_path if extended_path.exists() else _PROCESSED / "master_production_monthly.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"master_production_monthly.csv not found at {path}. "
                "Run:  python -m norwell.bin.run_pipeline --master"
            )
        return pd.read_csv(path, parse_dates=["date"])

    if field == ALL_FIELDS:
        frames = []
        for f in _PROCESSED.iterdir():
            path = f / "production_monthly.csv"
            if f.is_dir() and path.exists():
                df = pd.read_csv(path, parse_dates=["date"])
                df["field"] = f.name
                frames.append(df)
        if not frames:
            raise FileNotFoundError("No processed fields found.")
        return pd.concat(frames, ignore_index=True)

    path = _PROCESSED / field / "production_monthly.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"production_monthly.csv not found at {path}. "
            f"Run the pipeline first:  python -m norwell.bin.run_pipeline --field {field}"
        )
    df = pd.read_csv(path, parse_dates=["date"])
    df["field"] = field
    return df
