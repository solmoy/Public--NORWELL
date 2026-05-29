"""
Production page — historical monthly oil production for all analogue wells.
"""
import sys
from pathlib import Path
from utils.io import load_production, MASTER

# Path setup
_DASHBOARD = Path(__file__).parents[1]
_PROJECT   = Path(__file__).parents[3]
for _p in [str(_PROJECT), str(_DASHBOARD)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

st.set_page_config(page_title="norwell — Production", layout="wide")
st.title("Historical production")

try:
    production = load_production(MASTER)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

all_fields = sorted(production["field"].unique().tolist())
selected_fields = st.multiselect("Fields", all_fields, default=all_fields)

production = production[production["field"].isin(selected_fields)]

wells = sorted(production["well_name"].unique().tolist())
selected_wells = st.multiselect("Wells to display", wells, default=wells)

if not selected_wells:
    st.info("Select at least one well.")
    st.stop()

# ── Plot ─────────────────────────────────────────────────────────────────────
tab_rate, tab_cum, tab_oe, tab_table = st.tabs(["Monthly rate", "Cumulative", "Oil equivalent", "Data table"])

# Combine oil + condensate into a single liquid column (handles gas/condensate fields like Kristin)
condensate = production["condensate_sm3"] if "condensate_sm3" in production.columns else 0
production["liquid_sm3"] = production["oil_sm3"].fillna(0) + condensate

# Oil equivalent: liquid + gas/1000 (Norwegian standard: 1000 Sm³ gas = 1 Sm³oe)
gas = production["gas_sm3"] if "gas_sm3" in production.columns else 0
production["oe_sm3"] = production["liquid_sm3"] + gas / 1000

# Unique colour per well; label prefixed with field name for easy identification
colors = plt.cm.tab20.colors
well_colors  = {well: colors[i % len(colors)] for i, well in enumerate(wells)}
well_field   = production.drop_duplicates("well_name").set_index("well_name")["field"]

def well_label(well_name):
    field_name = well_field.get(well_name, "")
    return f"[{field_name}] {well_name}"

with tab_rate:
    fig, ax = plt.subplots(figsize=(11, 4))
    for well in selected_wells:
        df = production[production["well_name"] == well]
        df = df[df["liquid_sm3"] > 0].sort_values("date")
        ax.plot(df["date"], df["liquid_sm3"],
                marker=".", markersize=4, lw=1.4,
                label=well_label(well), color=well_colors[well])
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("Date")
    ax.set_ylabel("Oil + condensate (Sm³/month)")
    ax.set_title("Monthly liquid production rate (oil + condensate)")
    ax.legend(fontsize=8, ncol=3)
    ax.set_frame_on(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

with tab_cum:
    fig, ax = plt.subplots(figsize=(11, 4))
    for well in selected_wells:
        df = production[production["well_name"] == well].sort_values("date")
        cumulative = df["liquid_sm3"].cumsum()
        ax.plot(df["date"], cumulative / 1e6,
                lw=1.8, label=well_label(well), color=well_colors[well])
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative oil + condensate (MSm³)")
    ax.set_title("Cumulative liquid production (oil + condensate)")
    ax.legend(fontsize=8, ncol=3)
    ax.set_frame_on(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

with tab_oe:
    fig, ax = plt.subplots(figsize=(11, 4))
    for well in selected_wells:
        df = production[production["well_name"] == well].sort_values("date")
        cumulative = df["oe_sm3"].cumsum()
        ax.plot(df["date"], cumulative / 1e6,
                lw=1.8, label=well_label(well), color=well_colors[well])
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative oil equivalent (MSm³oe)")
    ax.set_title("Cumulative oil equivalent (oil + condensate + gas/1000)")
    ax.legend(fontsize=8, ncol=3)
    ax.set_frame_on(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    st.caption("Conversion: 1 Sm³oe = 1 Sm³ oil = 1 Sm³ condensate = 1 000 Sm³ gas (Norwegian standard)")

with tab_table:
    df_view = production[production["well_name"].isin(selected_wells)].copy()
    df_view["date"] = df_view["date"].dt.strftime("%Y-%m")
    show_cols = [c for c in [
        "field", "well_name", "date", "year", "month",
        "oil_sm3", "gas_sm3", "water_sm3", "operation_days",
    ] if c in df_view.columns]
    st.dataframe(
        df_view[show_cols].round(1),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(f"{len(df_view):,} rows")
