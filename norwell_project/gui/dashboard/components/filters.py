"""
Sidebar widgets for the planned well parameter inputs.

render_sidebar(metadata) → (n_analogues, filtered_metadata, hc_selected)

Sidebar order:
  1. Analogue pool    — main area, field, HC type
  2. Well Design      — orientation, well length, completion, recovery
  3. Geology          — formation, lithology, depositional environment
  4. Petrophysics     — perm, porosity, water sat, KH
  5. Bottom           — wells available metric, n_analogues input

Each parameter has a checkbox to activate it.  Only active parameters:
  - show their slider / selectbox
  - filter the analogue pool to wells that have data AND fall in the range
"""
import pandas as pd
import streamlit as st

from utils.constants import SLIDER_CONFIG


def _toggled_range_input(label: str, cfg_entry: dict, help_text: str, default_on: bool = False,
                         data_min=None, data_max=None):
    """
    Render a checkbox + two number_input fields (min / max).
    Returns (active, lo, hi, midpoint).
    When inactive returns (False, None, None, None).
    data_min / data_max: actual range in the current pool, shown in the help tooltip.
    """
    active = st.sidebar.checkbox(label, value=default_on, key=f"chk_{cfg_entry['label']}")
    if active:
        lo_default = float(cfg_entry["min"])
        hi_default = float(cfg_entry["max"])
        range_note = ""
        if data_min is not None and data_max is not None:
            range_note = f"\n\nData range in pool: {data_min:g} – {data_max:g}"
        full_help = help_text + range_note
        col_lo, col_hi = st.sidebar.columns(2)
        lo = col_lo.number_input(
            "Min", value=float(lo_default),
            min_value=float(cfg_entry["min"]), max_value=float(cfg_entry["max"]),
            step=float(cfg_entry["step"]), key=f"lo_{cfg_entry['label']}",
            help=full_help,
        )
        hi = col_hi.number_input(
            "Max", value=float(hi_default),
            min_value=float(cfg_entry["min"]), max_value=float(cfg_entry["max"]),
            step=float(cfg_entry["step"]), key=f"hi_{cfg_entry['label']}",
            help=full_help,
        )
        lo, hi = min(lo, hi), max(lo, hi)
        mid = (lo + hi) / 2
        return True, lo, hi, mid
    return False, None, None, None


def _toggled_selectbox(label: str, options: list, help_text: str = "", default_on: bool = False,
                       include_all: bool = False):
    """
    Render a checkbox + selectbox pair.
    Returns (active, selected_value).
    When include_all=True, an "All" option is prepended; selecting it returns (True, None).
    """
    active = st.sidebar.checkbox(label, value=default_on, key=f"chk_{label}")
    if active:
        full_options = (["All"] + options) if include_all else options
        val = st.sidebar.selectbox(label, options=full_options, help=help_text,
                                   key=f"sel_{label}", label_visibility="collapsed")
        return True, (None if val == "All" else val)
    return False, None


def render_sidebar(metadata: pd.DataFrame) -> tuple:
    """
    Render all sidebar controls.

    Returns
    -------
    n_analogues      : int         — max analogues to include in envelope
    filtered_metadata: pd.DataFrame — analogue pool after all active filters applied
    hc_selected      : list        — selected HC types
    """
    cfg         = SLIDER_CONFIG
    total_wells = len(metadata)
    pool        = metadata.iloc[0:0].copy()  # start empty — any filter opens the pool

    # ── Wells available + n_analogues placeholders (filled after filters run) ──
    _metric_placeholder = st.sidebar.empty()
    _nanalogues_placeholder = st.sidebar.empty()
    st.sidebar.divider()

    # ── 1. Analogue pool ──────────────────────────────────────────────────────
    st.sidebar.header("Analogue pool")

    # Main area — first filter; cascades into HC type and Fields below
    area_filter: list = []
    if "main_area" in metadata.columns:
        area_options = sorted(metadata["main_area"].dropna().unique().tolist())
        if len(area_options) > 1:
            area_filter = st.sidebar.multiselect(
                "Main area",
                options=area_options,
                default=[],
                help="Filter by geographic area. Leave empty to include all areas.",
            )
            if area_filter:
                pool = metadata[
                    metadata["main_area"].isin(area_filter) |
                    metadata["main_area"].isna()
                ].copy()

    # HC type — single selection; drives the fluid mode of the entire forecast
    # Uses fluid_type (OIL / GAS / GAS/CONDENSATE) — ambiguous wells already excluded
    _hc_source = pool if area_filter else metadata
    hc_options = sorted(_hc_source["fluid_type"].dropna().unique().tolist())
    hc_selected: str | None = None
    if hc_options:
        hc_selected = st.sidebar.selectbox(
            "HC type",
            options=hc_options,
            index=0 if len(hc_options) == 1 else None,
            placeholder="Select HC type...",
            help="Select one hydrocarbon type. The forecast uses only that fluid's production — oil for OIL wells, gas for GAS wells, gas + condensate for GAS/CONDENSATE wells.",
        )
        if hc_selected:
            if pool.empty:
                pool = metadata[metadata["fluid_type"] == hc_selected].copy()
            else:
                pool = pool[pool["fluid_type"] == hc_selected]

    # Fields — cascades from area + HC type (shows only fields in the current pool)
    field_filter: list = []
    if "field" in metadata.columns:
        _field_source = pool if (area_filter or hc_selected) else metadata
        field_options = sorted(_field_source["field"].dropna().unique().tolist())
        if field_options:
            field_filter = st.sidebar.multiselect(
                "Fields",
                options=field_options,
                default=[],
                help="Filter to specific fields. Leave empty to include all fields.",
            )
            if field_filter:
                if pool.empty:
                    pool = metadata[
                        metadata["field"].isin(field_filter) |
                        metadata["field"].isna()
                    ].copy()
                else:
                    pool = pool[
                        pool["field"].isin(field_filter) |
                        pool["field"].isna()
                    ]

    # Operator multiselect
    if "operator" in metadata.columns:
        _op_source = pool if not pool.empty else metadata
        operator_options = sorted(_op_source["operator"].dropna().unique().tolist())
        if operator_options:
            operator_filter = st.sidebar.multiselect(
                "Operator",
                options=operator_options,
                default=[],
                help="Filter to wells drilled by specific operators. Leave empty to include all.",
            )
            if operator_filter:
                pool = (pool if not pool.empty else metadata.copy())
                pool = pool[pool["operator"].isin(operator_filter) | pool["operator"].isna()]

    # Well age relative to field (whole years)
    if "field_age_relative_year" in metadata.columns:
        _age_source = pool if not pool.empty else metadata
        age_series = pd.to_numeric(_age_source["field_age_relative_year"], errors="coerce").dropna()
        if not age_series.empty:
            age_min = int(age_series.min())
            age_max = int(age_series.max())
            age_active = st.sidebar.checkbox(
                "Well Age (Relative to Field)",
                value=False,
                key="chk_field_age_relative_year",
                help="Filter wells by full years since field start of producing status.",
            )
            if age_active:
                age_lo, age_hi = st.sidebar.slider(
                    "Age range (years)",
                    min_value=age_min,
                    max_value=age_max,
                    value=(age_min, age_max),
                    step=1,
                    key="rng_field_age_relative_year",
                    help=(
                        "0 means production started within the first year of field production; "
                        "1 means between year 1 and 2, and so on."
                    ),
                )
                _age_pool = pool if not pool.empty else metadata.copy()
                age_values = pd.to_numeric(_age_pool["field_age_relative_year"], errors="coerce")
                pool = _age_pool[age_values.notna() & age_values.between(age_lo, age_hi)]

    # ── 2. Well Design & Completion ───────────────────────────────────────────
    st.sidebar.header("Well Design & Completion")

    # Orientation multiselect
    if "orientation" in metadata.columns:
        orientation_options = sorted(metadata["orientation"].dropna().unique().tolist())
        if orientation_options:
            orientation_filter = st.sidebar.multiselect(
                "Wellbore orientation",
                options=orientation_options,
                default=[],
                help="Filter by wellbore orientation. Leave empty to include all orientations.",
            )
            if orientation_filter:
                pool = pool[
                    pool["orientation"].isin(orientation_filter) |
                    pool["orientation"].isna()
                ]

    if "well_md_m" in pool.columns:
        active, lo, hi, mid = _toggled_range_input(
            "Total Depth (m RKB)", cfg["well_md_m"],
            "Measured total depth referenced to rotary kelly bushing (RKB).",
            data_min=pool["well_md_m"].min(), data_max=pool["well_md_m"].max(),
        )
        if active:
            well_md = pd.to_numeric(pool["well_md_m"], errors="coerce")
            pool = pool[well_md.notna() & well_md.between(lo, hi)]

    if "tvd_m" in pool.columns:
        active, lo, hi, mid = _toggled_range_input(
            "Total Vertical Depth (m RKB)", cfg["tvd_m"],
            "True vertical depth referenced to rotary kelly bushing (RKB).",
            data_min=pool["tvd_m"].min(), data_max=pool["tvd_m"].max(),
        )
        if active:
            tvd = pd.to_numeric(pool["tvd_m"], errors="coerce")
            pool = pool[tvd.notna() & tvd.between(lo, hi)]

    active, lo, hi, mid = _toggled_range_input(
        "Effective well length", cfg["effective_well_length_m"],
        "Planned effective (perforated) horizontal length in metres.",
        data_min=pool["effective_well_length_m"].min(), data_max=pool["effective_well_length_m"].max(),
    )
    if active:
        pool = pool[pool["effective_well_length_m"].notna() &
                    pool["effective_well_length_m"].between(lo, hi)]

    completions = sorted(metadata["well_completion_type"].dropna().unique().tolist())
    if completions:
        active, val = _toggled_selectbox("Completion type", completions, default_on=False)
        if active and val:
            pool = pool[pool["well_completion_type"] == val]

    recovery_strats = sorted(metadata["recovery_strategy"].dropna().unique().tolist())
    if recovery_strats:
        active, val = _toggled_selectbox("Recovery strategy", recovery_strats, default_on=False)
        if active and val:
            pool = pool[pool["recovery_strategy"] == val]

    # ── 3. Geology ────────────────────────────────────────────────────────────
    st.sidebar.header("Geology")

    active, val = _toggled_selectbox(
        "Formation",
        sorted(metadata["reservoir_formation"].dropna().unique().tolist()),
        default_on=False,
        include_all=True,
    )
    if active and val:
        pool = pool[pool["reservoir_formation"] == val]

    active, val = _toggled_selectbox(
        "Lithology",
        sorted(metadata["reservoir_lithology"].dropna().unique().tolist()),
        default_on=False,
        include_all=True,
    )
    if active and val:
        pool = pool[pool["reservoir_lithology"] == val]

    active, val = _toggled_selectbox(
        "Depositional environment",
        sorted(metadata["depositional_environment"].dropna().unique().tolist()),
        default_on=False,
        include_all=True,
    )
    if active and val:
        pool = pool[pool["depositional_environment"] == val]

    # ── 4. Petrophysics ───────────────────────────────────────────────────────
    st.sidebar.header("Petrophysics")

    active, lo, hi, mid = _toggled_range_input(
        "Average permeability", cfg["perm_avg"],
        (
            "Average permeability (mD) across the producing interval. "
            "Measures how easily fluids flow through the rock.\n\n"
            "< 1 mD: tight / poor reservoir\n"
            "1–10 mD: fair reservoir\n"
            "10–100 mD: good reservoir\n"
            "> 100 mD: excellent reservoir"
        ),
        data_min=pool["perm_avg"].min(), data_max=pool["perm_avg"].max(),
    )
    if active:
        pool = pool[pool["perm_avg"].notna() & pool["perm_avg"].between(lo, hi)]

    active, lo, hi, mid = _toggled_range_input(
        "Effective porosity", cfg["poro_eff_avg"],
        (
            "Fraction of rock volume available for fluid storage (e.g. 0.15 = 15%). "
            "Excludes isolated pores that fluids cannot access.\n\n"
            "< 0.05: poor reservoir\n"
            "0.05–0.10: fair reservoir\n"
            "0.10–0.20: good reservoir\n"
            "> 0.20: excellent reservoir"
        ),
        data_min=pool["poro_eff_avg"].min(), data_max=pool["poro_eff_avg"].max(),
    )
    if active:
        pool = pool[pool["poro_eff_avg"].notna() & pool["poro_eff_avg"].between(lo, hi)]

    active, lo, hi, mid = _toggled_range_input(
        "Water saturation", cfg["water_sat_avg"],
        (
            "Fraction of pore space occupied by water (e.g. 0.25 = 25%). "
            "Lower values indicate more space for hydrocarbons.\n\n"
            "< 0.20: good (low water, high HC saturation)\n"
            "0.20–0.40: fair\n"
            "> 0.40: poor (high water cut risk)"
        ),
        data_min=pool["water_sat_avg"].min(), data_max=pool["water_sat_avg"].max(),
    )
    if active:
        pool = pool[pool["water_sat_avg"].notna() & pool["water_sat_avg"].between(lo, hi)]

    active, lo, hi, mid = _toggled_range_input(
        "KH (perm × net pay)", cfg["kh_sum"],
        (
            "Sum of (permeability × depth-step) across the net pay interval (mD·m)."
        ),
        data_min=pool["kh_sum"].min(), data_max=pool["kh_sum"].max(),
    )
    if active:
        pool = pool[pool["kh_sum"].notna() & pool["kh_sum"].between(lo, hi)]

    # ── 5. Fill top placeholders ──────────────────────────────────────────────
    n_pool = len(pool)

    _metric_placeholder.metric(
        "Wells available for forecast",
        f"{n_pool} / {total_wells}",
        help="Wells remaining after all active filters / total NCS wells.",
    )

    if n_pool > 1:
        n_analogues = int(_nanalogues_placeholder.number_input(
            "Max analogues to use",
            min_value=1,
            max_value=n_pool,
            value=n_pool,
            step=1,
            help="Number of wells to include in the forecast envelope. All pool wells are used by default.",
        ))
    elif n_pool == 1:
        _nanalogues_placeholder.caption("Max analogues: 1 (only 1 well in pool)")
        n_analogues = 1
    else:
        _nanalogues_placeholder.caption("Select a main area, field, or HC type to populate the pool.")
        n_analogues = 0

    return n_analogues, pool, hc_selected
