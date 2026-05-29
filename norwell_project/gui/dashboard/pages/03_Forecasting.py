"""
Forecasting page — the main well planning tool.

The sidebar has pool filters (hard exclusions — narrow the candidate well pool):
    Analogue pool  — HC type, main area, fields
    Well Design    — wellbore orientation, well length, completion type, recovery strategy
    Geology        — formation, lithology, depositional environment
    Petrophysics   — permeability, KH, water saturation, porosity

On every interaction Streamlit re-runs this script, which:
  1. Applies pool filters to narrow the candidate pool
  2. Aligns their production to months-since-first-oil  (align_production)
  3. Computes P10/P50/P90 envelopes  (build_envelope / cumulative_envelope)
  4. Renders results in three tabs: Forecast / Analogues / Historical
     The Forecast tab label and fluid type are driven by the HC type selection.
"""
import sys
from pathlib import Path
import pandas as pd

# Path setup — must come before any local or norwell imports
_DASHBOARD = Path(__file__).parents[1]   # gui/dashboard/
_PROJECT   = Path(__file__).parents[3]   # norwell_project/
for _p in [str(_PROJECT), str(_DASHBOARD)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st

from utils.io import load_metadata, load_production, MASTER
from components.filters import render_sidebar
from components.charts import (
    plot_rate_envelope,
    plot_cumulative_envelope,
    plot_cumulative_envelope_operation_days,
)

from norwell.forecast.build_envelope import (
    align_production,
    align_cumulative_by_operation_days,
    build_envelope,
    build_cumulative_envelope_by_days,
    build_cumulative_envelope,
)

st.set_page_config(
    page_title="norwell — Forecasting",
    page_icon="🛢",
    layout="wide",
)

st.title("Well planning — production forecast")
st.markdown(
    "Use the sidebar to filter the analogue well pool. "
    "**Pool filters** (HC type, area, geology, completion, petrophysics) narrow the candidate pool by hard exclusion. "
    "The P10/P50/P90 forecast is built from all wells in the filtered pool with equal weighting."
)

# ── Load data ────────────────────────────────────────────────────────────────
try:
    metadata   = load_metadata(MASTER)
    production = load_production(MASTER)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

# ── Sidebar: analogue pool filters ───────────────────────────────────────────
n_analogues, metadata, hc_selected = render_sidebar(metadata)

# ── Determine fluid mode from selected HC type ────────────────────────────────
# Fluid mode is set directly from the HC type selectbox — no mixed mode possible.
# Each HC type uses only its own fluid's production column(s):
#   OIL            → oil_sm3 only
#   GAS            → gas_sm3 only
#   GAS/CONDENSATE → gas_sm3 (main) + condensate_sm3 (separate envelope)
if hc_selected == "OIL":
    _fluid_mode, _tab_label, _has_condensate = "oil",  "Oil forecast",  False
elif hc_selected == "GAS":
    _fluid_mode, _tab_label, _has_condensate = "gas",  "Gas forecast",  False
elif hc_selected == "GAS/CONDENSATE":
    _fluid_mode, _tab_label, _has_condensate = "gas",  "Gas forecast",  True
else:
    _fluid_mode, _tab_label, _has_condensate = "none", "Forecast",      False

# ── Run pipeline ──────────────────────────────────────────────────────────────
ranked = metadata.copy().reset_index(drop=True)
ranked["rank"]             = range(1, len(ranked) + 1)
ranked["similarity_score"] = 1.0

# Pre-filter production to only the top-N wells to speed up alignment
top_wells      = ranked["well_name"].iloc[:n_analogues].tolist() if not ranked.empty else []
production_top = production[production["well_name"].isin(top_wells)] if top_wells else production

# Cohort used for operation-time graph: wells with any positive operation_days
if "operation_days" in production_top.columns:
    _op = pd.to_numeric(production_top["operation_days"], errors="coerce").fillna(0)
    operation_wells = set(production_top.loc[_op > 0, "well_name"].astype(str).unique())
else:
    operation_wells = set()

ranked_monthly = ranked.copy()
ranked_operation = ranked[ranked["well_name"].isin(operation_wells)].copy()

n_analogues_monthly = min(n_analogues, len(ranked_monthly))
n_analogues_operation = min(n_analogues, len(ranked_operation))

# Only compute the envelopes relevant to the selected HC type
_empty = pd.DataFrame()

if _fluid_mode in ("oil", "none"):
    aligned = align_production(ranked_monthly, production_top, n_analogues=n_analogues_monthly)
    env_rate = build_envelope(aligned, rate_col="rate_sm3_per_day")
    env      = build_envelope(aligned, rate_col="oil_sm3")
    cum     = build_cumulative_envelope(aligned)
    aligned_days = align_cumulative_by_operation_days(
        ranked_operation,
        production_top,
        n_analogues=n_analogues_operation,
        fluid="liquid",
    )
    cum_days = build_cumulative_envelope_by_days(aligned_days)
else:
    aligned, env_rate, env, cum = _empty, _empty, _empty, _empty
    aligned_days, cum_days = _empty, _empty

if _fluid_mode == "gas":
    aligned_gas = align_production(
        ranked_monthly,
        production_top,
        n_analogues=n_analogues_monthly,
        fluid="gas",
    )
    env_gas_rate = build_envelope(aligned_gas, rate_col="rate_sm3_per_day")
    env_gas      = build_envelope(aligned_gas, rate_col="oil_sm3")
    cum_gas     = build_cumulative_envelope(aligned_gas)
    aligned_gas_days = align_cumulative_by_operation_days(
        ranked_operation,
        production_top,
        n_analogues=n_analogues_operation,
        fluid="gas",
    )
    cum_gas_days = build_cumulative_envelope_by_days(aligned_gas_days)
else:
    aligned_gas, env_gas_rate, env_gas, cum_gas = _empty, _empty, _empty, _empty
    aligned_gas_days, cum_gas_days = _empty, _empty

# Condensate envelope — only when pool contains GAS/CONDENSATE wells (no oil)
if _fluid_mode == "gas" and _has_condensate:
    aligned_cond = align_production(
        ranked_monthly,
        production_top,
        n_analogues=n_analogues_monthly,
        fluid="liquid",
    )
    env_cond_rate = build_envelope(aligned_cond, rate_col="rate_sm3_per_day")
    env_cond      = build_envelope(aligned_cond, rate_col="oil_sm3")
    cum_cond     = build_cumulative_envelope(aligned_cond)
    aligned_cond_days = align_cumulative_by_operation_days(
        ranked_operation,
        production_top,
        n_analogues=n_analogues_operation,
        fluid="liquid",
    )
    cum_cond_days = build_cumulative_envelope_by_days(aligned_cond_days)
else:
    aligned_cond, env_cond_rate, env_cond, cum_cond = _empty, _empty, _empty, _empty
    aligned_cond_days, cum_cond_days = _empty, _empty

# Attach field names to aligned DataFrames for chart labels
if "field" in ranked.columns:
    _field_map = ranked.drop_duplicates("well_name").set_index("well_name")["field"]
    if not aligned.empty:
        aligned = aligned.copy()
        aligned["field"] = aligned["well_name"].map(_field_map)
    if not aligned_gas.empty:
        aligned_gas = aligned_gas.copy()
        aligned_gas["field"] = aligned_gas["well_name"].map(_field_map)
    if not aligned_cond.empty:
        aligned_cond = aligned_cond.copy()
        aligned_cond["field"] = aligned_cond["well_name"].map(_field_map)
    if not aligned_days.empty:
        aligned_days = aligned_days.copy()
        aligned_days["field"] = aligned_days["well_name"].map(_field_map)
    if not aligned_gas_days.empty:
        aligned_gas_days = aligned_gas_days.copy()
        aligned_gas_days["field"] = aligned_gas_days["well_name"].map(_field_map)
    if not aligned_cond_days.empty:
        aligned_cond_days = aligned_cond_days.copy()
        aligned_cond_days["field"] = aligned_cond_days["well_name"].map(_field_map)

# ── Summary metrics ───────────────────────────────────────────────────────────
_main_cum  = cum if not cum.empty else cum_gas
_main_env  = env if not env.empty else env_gas

# Read persisted slider value from session_state (set on previous rerun).
# On first load the key is absent → falls back to the last month of the data.
_horizon_key = "forecast_months_oil" if not env.empty else "gas_forecast_slider"
_horizon_val = st.session_state.get(_horizon_key)

n_wells_start = int(_main_env["n_wells"].iloc[0]) if not _main_env.empty else 0
if not _main_env.empty:
    if _horizon_val is not None:
        _env_at_horizon = _main_env[_main_env["month_num"] <= _horizon_val]
        n_wells_end = int(_env_at_horizon["n_wells"].iloc[-1]) if not _env_at_horizon.empty else n_wells_start
    else:
        n_wells_end = int(_main_env["n_wells"].iloc[-1])
else:
    n_wells_end = 0

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(
    "Wells in pool",
    len(metadata),
    help="Analogue wells remaining after all active filters.",
)
col2.metric(
    "Op-time eligible wells",
    len(ranked_operation),
    help="Wells in the filtered pool with at least one month where operation_days > 0.",
)
col3.metric(
    "Analogues in envelope",
    f"{n_wells_start} → {n_wells_end}" if n_wells_start != n_wells_end else str(n_wells_start),
    help="Wells contributing at month 1 → wells still producing at the end of the forecast. Wells drop out naturally when their production history ends — no extrapolation.",
)
col4.metric(
    "P50 cumulative (MSm³)",
    f"{_main_cum['p50'].iloc[-1]/1e6:.2f}" if not _main_cum.empty else "—"
)
col5.metric("Forecast months", len(_main_env) if not _main_env.empty else 0)

if 0 < n_wells_start < 20:
    st.warning(
        f"⚠️ Only **{n_wells_start} wells** are contributing to this forecast. "
        "Fewer than 20 wells gives less reliable P10/P50/P90 estimates — "
        "consider broadening your filters. Regions with fewer than 20 wells are "
        "highlighted in orange on the charts."
    )

st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_forecast, tab_analogues = st.tabs(
    [_tab_label, "Analogues"]
)

# ── Forecast tab ─────────────────────────────────────────────────────────────
with tab_forecast:

    # ── Oil section ───────────────────────────────────────────────────────────
    if _fluid_mode in ("oil", "none"):
        if env.empty:
            st.warning(
                "No liquid production data found for the selected analogues. "
                "Try increasing the number of analogues or broadening your filters."
            )
        else:
            _oil_ylabel = "Cumulative oil (MSm³)"
            max_months  = int(env["month_num"].max())

            # Read previous run's control values so charts render before widgets
            _fm_oil = max(12, min(int(st.session_state.get("forecast_months_oil", min(max_months, 60))), max_months))
            _op_oil = st.session_state.get("use_op_days_oil", False)
            _sr_oil = st.session_state.get("show_rate_oil", False)
            _sc_oil = st.session_state.get("show_cum_oil_days" if _op_oil else "show_cum_oil", False)

            cum_plot      = cum[cum["month_num"] <= _fm_oil].copy()
            env_rate_plot = env_rate[env_rate["month_num"] <= _fm_oil].copy()
            aligned_plot  = aligned[aligned["month_num"] <= _fm_oil].copy() \
                if not aligned.empty else aligned

            if _op_oil and not cum_days.empty:
                _op_hz = min(int(cum_days["day_num"].max()), int(_fm_oil * 30))
                _cum_days_plot = cum_days[cum_days["day_num"] <= _op_hz].copy()
                _aligned_days_plot = aligned_days[aligned_days["day_num"] <= _op_hz].copy() \
                    if not aligned_days.empty else aligned_days
            else:
                _cum_days_plot = None

            # ── Charts with toggles directly underneath each plot ─────────────
            c_rate, c_cum = st.columns(2)
            with c_rate:
                st.plotly_chart(
                    plot_rate_envelope(
                        env_rate_plot,
                        title="Rate forecast — P10/P50/P90",
                        ylabel="Oil rate (Sm³/day)",
                        aligned_df=aligned_plot if _sr_oil else None,
                    ),
                    use_container_width=True,
                )
                st.toggle(
                    "Show analogues", value=False, key="show_rate_oil",
                    help="Overlay each analogue well's monthly production rate on the chart.",
                )
            with c_cum:
                if _op_oil:
                    if _cum_days_plot is None:
                        st.warning("No operation-time data available for this analogue set.")
                    else:
                        st.plotly_chart(
                            plot_cumulative_envelope_operation_days(
                                _cum_days_plot,
                                title="Cumulative forecast — P10/P50/P90",
                                ylabel="Cumulative oil (MSm³)",
                                aligned_df=_aligned_days_plot if _sc_oil else None,
                            ),
                            use_container_width=True,
                        )
                        st.caption("Operation-time graph uses analogue history only.")
                else:
                    st.plotly_chart(
                        plot_cumulative_envelope(
                            cum_plot,
                            title="Cumulative forecast — P10/P50/P90",
                            ylabel=_oil_ylabel,
                            aligned_df=aligned_plot if _sc_oil else None,
                            rate_df=env_rate_plot,
                        ),
                        use_container_width=True,
                    )
                if _op_oil:
                    st.toggle(
                        "Show analogues", value=False, key="show_cum_oil_days",
                        help="Overlay each analogue well's cumulative production against operation days.",
                    )
                else:
                    st.toggle(
                        "Show analogues", value=False, key="show_cum_oil",
                        help="Overlay each analogue well's actual cumulative production on the chart.",
                    )
                use_op_days_oil = st.toggle(
                    "X-axis: operation days",
                    value=False,
                    key="use_op_days_oil",
                    help="Switch the cumulative chart x-axis from calendar months to cumulative operation days.",
                )
                if use_op_days_oil:
                    st.warning(
                        "⚠️ **Advanced mode** — The x-axis shows cumulative operation days, not calendar months. "
                        f"Only wells with recorded operation_days data are included "
                        f"(**{len(ranked_operation)}** of {len(ranked)} wells in the filtered pool). "
                    )

            # ── Forecast horizon at the bottom ────────────────────────────────
            col_hz, col_fw = st.columns([3, 1])
            with col_hz:
                forecast_months = st.slider(
                    "Forecast horizon (months)",
                    min_value=12, max_value=max_months, value=min(max_months, 60), step=6,
                    key="forecast_months_oil",
                    help="Trim the forecast to fewer months than the full analogue data range.",
                )
                st.caption(f"{forecast_months} months ({forecast_months / 12:.1f} years)")
            with col_fw:
                st.metric("Analogue data up to", f"{max_months} months ({max_months / 12:.1f} yrs)")

            with st.expander("Cumulative recovery — numbers"):
                last = cum_plot.iloc[-1]
                st.markdown(
                    f"""
                    | Scenario | Cumulative (Sm³) | Cumulative (MSm³) |
                    |----------|-----------------|-------------------|
                    | P10 (optimistic)  | {last['p10']:>12,.0f} | {last['p10']/1e6:.3f} |
                    | P50 (base case)   | {last['p50']:>12,.0f} | {last['p50']/1e6:.3f} |
                    | P90 (pessimistic) | {last['p90']:>12,.0f} | {last['p90']/1e6:.3f} |
                    """
                )

    # ── Gas section ───────────────────────────────────────────────────────────
    if _fluid_mode == "gas":
        if env_gas.empty:
            st.warning(
                "No gas production data found for the selected analogues. "
                "The analogue wells may not produce gas, or gas data is unavailable."
            )
        else:
            gas_max_months = int(env_gas["month_num"].max())

            # Read previous run's control values so charts render before widgets
            _fm_gas = max(12, min(int(st.session_state.get("gas_forecast_slider", min(gas_max_months, 60))), gas_max_months))
            _op_gas = st.session_state.get("use_op_days_gas", False)
            _sr_gas = st.session_state.get("show_rate_gas", False)
            _sc_gas = st.session_state.get("show_cum_gas_days" if _op_gas else "show_analogues_gas", False)

            cum_gas_plot      = cum_gas[cum_gas["month_num"] <= _fm_gas].copy()
            env_gas_rate_plot = env_gas_rate[env_gas_rate["month_num"] <= _fm_gas].copy()
            aligned_gas_plot  = aligned_gas[aligned_gas["month_num"] <= _fm_gas].copy() \
                if not aligned_gas.empty else aligned_gas

            if _op_gas and not cum_gas_days.empty:
                _op_hz_gas = min(int(cum_gas_days["day_num"].max()), int(_fm_gas * 30))
                _cum_gas_days_plot = cum_gas_days[cum_gas_days["day_num"] <= _op_hz_gas].copy()
                _aligned_gas_days_plot = aligned_gas_days[aligned_gas_days["day_num"] <= _op_hz_gas].copy() \
                    if not aligned_gas_days.empty else aligned_gas_days
            else:
                _cum_gas_days_plot = None

            # ── Charts with toggles directly underneath each plot ─────────────
            c_rate, c_cum = st.columns(2)
            with c_rate:
                st.plotly_chart(
                    plot_rate_envelope(
                        env_gas_rate_plot,
                        title="Rate forecast — P10/P50/P90",
                        ylabel="Gas rate (Sm³/day)",
                        aligned_df=aligned_gas_plot if _sr_gas else None,
                    ),
                    use_container_width=True,
                )
                st.toggle(
                    "Show analogues", value=False, key="show_rate_gas",
                    help="Overlay each analogue well's monthly gas rate on the chart.",
                )
            with c_cum:
                if _op_gas:
                    if _cum_gas_days_plot is None:
                        st.warning("No operation-time data available for this gas analogue set.")
                    else:
                        st.plotly_chart(
                            plot_cumulative_envelope_operation_days(
                                _cum_gas_days_plot,
                                title="Cumulative forecast — P10/P50/P90",
                                ylabel="Cumulative gas (MSm³)",
                                aligned_df=_aligned_gas_days_plot if _sc_gas else None,
                            ),
                            use_container_width=True,
                        )
                        st.caption("Operation-time graph uses analogue history only.")
                else:
                    st.plotly_chart(
                        plot_cumulative_envelope(
                            cum_gas_plot,
                            title="Cumulative forecast — P10/P50/P90",
                            ylabel="Cumulative gas (MSm³)",
                            aligned_df=aligned_gas_plot if _sc_gas else None,
                            rate_df=env_gas_rate_plot,
                        ),
                        use_container_width=True,
                    )
                if _op_gas:
                    st.toggle(
                        "Show analogues", value=False, key="show_cum_gas_days",
                        help="Overlay each analogue well's cumulative gas against operation days.",
                    )
                else:
                    st.toggle(
                        "Show analogues", value=False, key="show_analogues_gas",
                        help="Overlay each analogue well's actual cumulative gas on the chart.",
                    )
                use_op_days_gas = st.toggle(
                    "X-axis: operation days",
                    value=False,
                    key="use_op_days_gas",
                    help="Switch the cumulative chart x-axis from calendar months to cumulative operation days.",
                )
                if use_op_days_gas:
                    st.warning(
                        "⚠️ **Advanced mode** — The x-axis shows cumulative operation days, not calendar months. "
                        f"Only wells with recorded operation_days data are included "
                        f"(**{len(ranked_operation)}** of {len(ranked)} wells in the filtered pool). "
                        "No decline extrapolation is applied in this view."
                    )

            # ── Forecast horizon at the bottom ────────────────────────────────
            col_hz, col_fw = st.columns([3, 1])
            with col_hz:
                forecast_months_gas = st.slider(
                    "Forecast horizon (months)",
                    min_value=12, max_value=gas_max_months, value=min(gas_max_months, 60), step=6,
                    key="gas_forecast_slider",
                    help="Trim the gas forecast to fewer months than the full analogue data range.",
                )
                st.caption(f"{forecast_months_gas} months ({forecast_months_gas / 12:.1f} years)")
            with col_fw:
                st.metric("Analogue gas data up to", f"{gas_max_months} months ({gas_max_months / 12:.1f} yrs)")

            with st.expander("Cumulative gas recovery — numbers"):
                last = cum_gas_plot.iloc[-1]
                st.markdown(
                    f"""
                    | Scenario | Cumulative (Sm³) | Cumulative (MSm³) |
                    |----------|-----------------|-------------------|
                    | P10 (optimistic)  | {last['p10']:>12,.0f} | {last['p10']/1e6:.3f} |
                    | P50 (base case)   | {last['p50']:>12,.0f} | {last['p50']/1e6:.3f} |
                    | P90 (pessimistic) | {last['p90']:>12,.0f} | {last['p90']/1e6:.3f} |
                    """
                )

    # ── Condensate section (GAS/CONDENSATE pools only) ────────────────────────
    if _fluid_mode == "gas" and _has_condensate:
        st.divider()
        st.subheader("Condensate forecast")
        if env_cond.empty:
            st.warning(
                "No condensate production data found for the selected analogues. "
                "The wells may report gas only, or condensate data is unavailable."
            )
        else:
            cond_max_months = int(env_cond["month_num"].max())

            # Read previous run's control values so charts render before widgets
            _fm_cond = max(12, min(int(st.session_state.get("cond_forecast_slider", min(cond_max_months, 60))), cond_max_months))
            _op_cond = st.session_state.get("use_op_days_cond", False)
            _sr_cond = st.session_state.get("show_rate_cond", False)
            _sc_cond = st.session_state.get("show_cum_cond_days" if _op_cond else "show_analogues_cond", False)

            cum_cond_plot      = cum_cond[cum_cond["month_num"] <= _fm_cond].copy()
            env_cond_rate_plot = env_cond_rate[env_cond_rate["month_num"] <= _fm_cond].copy()
            aligned_cond_plot  = aligned_cond[aligned_cond["month_num"] <= _fm_cond].copy() \
                if not aligned_cond.empty else aligned_cond

            if _op_cond and not cum_cond_days.empty:
                _op_hz_cond = min(int(cum_cond_days["day_num"].max()), int(_fm_cond * 30))
                _cum_cond_days_plot = cum_cond_days[cum_cond_days["day_num"] <= _op_hz_cond].copy()
                _aligned_cond_days_plot = aligned_cond_days[aligned_cond_days["day_num"] <= _op_hz_cond].copy() \
                    if not aligned_cond_days.empty else aligned_cond_days
            else:
                _cum_cond_days_plot = None

            # ── Charts with toggles directly underneath each plot ─────────────
            c_rate, c_cum = st.columns(2)
            with c_rate:
                st.plotly_chart(
                    plot_rate_envelope(
                        env_cond_rate_plot,
                        title="Rate forecast — P10/P50/P90",
                        ylabel="Condensate rate (Sm³/day)",
                        aligned_df=aligned_cond_plot if _sr_cond else None,
                    ),
                    use_container_width=True,
                )
                st.toggle(
                    "Show analogues", value=False, key="show_rate_cond",
                    help="Overlay each analogue well's monthly condensate rate on the chart.",
                )
            with c_cum:
                if _op_cond:
                    if _cum_cond_days_plot is None:
                        st.warning("No operation-time data available for this condensate analogue set.")
                    else:
                        st.plotly_chart(
                            plot_cumulative_envelope_operation_days(
                                _cum_cond_days_plot,
                                title="Cumulative forecast — P10/P50/P90",
                                ylabel="Cumulative condensate (MSm³)",
                                aligned_df=_aligned_cond_days_plot if _sc_cond else None,
                            ),
                            use_container_width=True,
                        )
                        st.caption("Operation-time graph uses analogue history only.")
                else:
                    st.plotly_chart(
                        plot_cumulative_envelope(
                            cum_cond_plot,
                            title="Cumulative forecast — P10/P50/P90",
                            ylabel="Cumulative condensate (MSm³)",
                            aligned_df=aligned_cond_plot if _sc_cond else None,
                            rate_df=env_cond_rate_plot,
                        ),
                        use_container_width=True,
                    )
                if _op_cond:
                    st.toggle(
                        "Show analogues", value=False, key="show_cum_cond_days",
                        help="Overlay each analogue well's cumulative condensate against operation days.",
                    )
                else:
                    st.toggle(
                        "Show analogues", value=False, key="show_analogues_cond",
                        help="Overlay each analogue well's actual cumulative condensate on the chart.",
                    )
                use_op_days_cond = st.toggle(
                    "X-axis: operation days",
                    value=False,
                    key="use_op_days_cond",
                    help="Switch the cumulative chart x-axis from calendar months to cumulative operation days.",
                )
                if use_op_days_cond:
                    st.warning(
                        "⚠️ **Advanced mode** — The x-axis shows cumulative operation days, not calendar months. "
                        f"Only wells with recorded operation_days data are included "
                        f"(**{len(ranked_operation)}** of {len(ranked)} wells in the filtered pool). "
                        "No decline extrapolation is applied in this view."
                    )

            # ── Forecast horizon at the bottom ────────────────────────────────
            col_hz, col_fw = st.columns([3, 1])
            with col_hz:
                forecast_months_cond = st.slider(
                    "Forecast horizon (months)",
                    min_value=12, max_value=cond_max_months, value=min(cond_max_months, 60), step=6,
                    key="cond_forecast_slider",
                    help="Trim the condensate forecast to fewer months than the full analogue data range.",
                )
                st.caption(f"{forecast_months_cond} months ({forecast_months_cond / 12:.1f} years)")
            with col_fw:
                st.metric("Analogue condensate data up to", f"{cond_max_months} months ({cond_max_months / 12:.1f} yrs)")

            with st.expander("Cumulative condensate recovery — numbers"):
                last = cum_cond_plot.iloc[-1]
                st.markdown(
                    f"""
                    | Scenario | Cumulative (Sm³) | Cumulative (MSm³) |
                    |----------|-----------------|-------------------|
                    | P10 (optimistic)  | {last['p10']:>12,.0f} | {last['p10']/1e6:.3f} |
                    | P50 (base case)   | {last['p50']:>12,.0f} | {last['p50']/1e6:.3f} |
                    | P90 (pessimistic) | {last['p90']:>12,.0f} | {last['p90']/1e6:.3f} |
                    """
                )

    # ── Empty state ───────────────────────────────────────────────────────────
    if _fluid_mode == "none":
        st.info("Select an **HC type** in the sidebar (OIL, GAS, or GAS/CONDENSATE) to populate the well pool and generate a forecast.")

# ── Analogues tab ─────────────────────────────────────────────────────────────
with tab_analogues:
    st.subheader("Analogue wells")
    show_cols = [c for c in ["field", "well_name", "fluid_type", "reservoir_formation",
                              "perm_avg", "poro_eff_avg", "water_sat_avg", "kh_sum",
                              "effective_well_length_m"]
                 if c in ranked.columns]
    st.dataframe(
        ranked[show_cols].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )
