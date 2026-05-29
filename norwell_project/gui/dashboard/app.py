"""
NORWELL — Well Planning Dashboard

Entry point.  Run with:
    streamlit run gui/dashboard/app.py

from inside norwell_project/.
"""
import sys
from pathlib import Path

# ── Path setup (must come before any norwell imports) ────────────────────────
_DASHBOARD = Path(__file__).parent          # gui/dashboard/
_PROJECT   = Path(__file__).parents[2]      # norwell_project/

for _p in [str(_PROJECT), str(_DASHBOARD)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── Streamlit ────────────────────────────────────────────────────────────────
import streamlit as st

from utils.io import load_metadata, load_production, MASTER

st.set_page_config(
    page_title="NORWELL — Well Planning",
    page_icon="🛢",
    layout="wide",
)

st.title("NORWELL — Well Planning Tool")
st.markdown(
    """
    Analogue pool: **Norwegian Continental Shelf — all production wells**

    | Page | Description |
    |------|-------------|
    | **Forecasting** | Define your planned well → P10/P50/P90 forecast |
    | **Metadata** | Browse petrophysical metadata for all analogue wells |

    ### How it works

    1. Use the **sidebar filters** on the Forecasting page to narrow the analogue pool
       by HC type, area, field, well design, geology, and petrophysical ranges.
       Filters are **hard exclusions** — a well either passes or is removed entirely.
    2. **All wells that pass the filters are weighted equally.** There is no similarity
       scoring; every well in the filtered pool contributes with the same weight.
    3. Each well's production history is aligned to *months since first production*,
       removing the effect of different calendar start dates.
    4. P10/P50/P90 envelopes are computed across all equally-weighted analogue wells
       at each month, giving a probabilistic forecast for the filtered pool.
    """
)

st.divider()
st.subheader("Analogue pool — Norwegian Continental Shelf")

try:
    metadata   = load_metadata(MASTER)
    production = load_production(MASTER)

    col1, col2, col3 = st.columns(3)
    liq = production["oil_sm3"].fillna(0)
    if "condensate_sm3" in production.columns:
        liq = liq + production["condensate_sm3"].fillna(0)
    production = production.copy()
    production["_liq"] = liq
    n_producers = int((production.groupby("well_name")["_liq"].sum() > 0).sum())

    col1.metric("Wells in pool", f"{len(metadata):,}")
    col2.metric("Production records", f"{len(production):,}")
    col3.metric("Active producers", f"{n_producers:,}")

    show_cols = [c for c in [
        "well_name", "main_area", "npdid", "purpose", "content", "status",
        "well_md_m", "tvd_m", "operator", "orientation",
    ] if c in metadata.columns]
    st.dataframe(
        metadata[show_cols].round(3),
        use_container_width=True,
        hide_index=True,
    )

except FileNotFoundError as exc:
    st.error(str(exc))
    st.info(
        "Run the master pipeline first:\n\n"
        "```\ncd norwell_project\n"
        "python -m norwell.bin.run_pipeline --master\n```"
    )
