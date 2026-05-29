"""
Metadata page — browse and filter the analogue well database.
"""
import sys
from pathlib import Path

# Path setup — must come before any local imports
_DASHBOARD = Path(__file__).parents[1]   # gui/dashboard/
_PROJECT   = Path(__file__).parents[3]   # norwell_project/
for _p in [str(_PROJECT), str(_DASHBOARD)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
import pandas as pd

from utils.io import load_metadata, MASTER

st.set_page_config(page_title="norwell — Metadata", layout="wide")
st.title("Analogue well metadata")

try:
    metadata = load_metadata(MASTER)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# ── Column selector ──────────────────────────────────────────────────────────
all_cols = metadata.columns.tolist()

default_cols = [c for c in [
    "well_name", "main_area", "npdid", "purpose", "content", "status",
    "well_md_m", "tvd_m", "operator", "orientation",
] if c in all_cols]

selected_cols = st.multiselect(
    "Columns to display",
    options=all_cols,
    default=default_cols,
)

if not selected_cols:
    st.info("Select at least one column above.")
    st.stop()

# ── Show table ───────────────────────────────────────────────────────────────
st.dataframe(
    metadata[selected_cols].round(4),
    use_container_width=True,
    hide_index=True,
)

st.caption(f"{len(metadata)} wells  ·  {len(all_cols)} columns in dataset")

# ── Quick stats ───────────────────────────────────────────────────────────────
numeric_cols = [c for c in selected_cols if pd.api.types.is_numeric_dtype(metadata[c])]
if numeric_cols:
    with st.expander("Descriptive statistics"):
        st.dataframe(
            metadata[numeric_cols].describe().round(4),
            use_container_width=True,
        )
