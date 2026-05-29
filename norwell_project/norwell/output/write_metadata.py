from pathlib import Path

import pandas as pd


def summarize_well(header: dict, curves: pd.DataFrame) -> dict:
    """
    Combine well header info with curve statistics into a single summary row.

    Parameters
    ----------
    header : dict
        Output of parse_las_header — well-level metadata.
    curves : pd.DataFrame
        Cleaned curve data (output of drop_empty_rows).
        Index is depth_m.

    Returns
    -------
    dict with one row of metadata + statistics per well.
    """
    depth_index = curves.index.dropna()
    depth_top  = depth_index.min() if len(depth_index) else None
    depth_base = depth_index.max() if len(depth_index) else None

    # Effective well length:
    #   if pay flag exists (PayFlag/NetPay mapped to pay_flag), use only pay rows
    #   where pay_flag == 1; else fall back to all valid rows.
    #   Length = n_rows × median depth interval.
    if len(depth_index) > 1:
        step_m = round(float(depth_index.to_series().diff().median()), 4)
        if "pay_flag" in curves.columns:
            pay = pd.to_numeric(curves["pay_flag"], errors="coerce")
            n_effective_rows = int((pay == 1).sum())
        else:
            n_effective_rows = len(curves)
        effective_well_length_m = round(n_effective_rows * step_m, 2)
    else:
        effective_well_length_m = None

    row = {
        # Well identity
        "field":         header.get("field"),
        "well_name":     header.get("well_name"),
        "npdid":         None,   # filled after SODIR join
        "main_area":     None,   # filled after SODIR join

        # Well classification (from SODIR)
        "purpose":               None,   # filled after SODIR join
        "status":                None,   # filled after SODIR join
        "content":               None,   # filled after SODIR join
        "orientation":           None,   # filled after SODIR join
        "well_completion_type":  None,   # not available in SODIR
        "recovery_strategy":     None,   # not available in SODIR
        "notes":                 None,   # filled by join_overrides()

        # Depth and geometry
        "well_md_m":             None,   # filled after SODIR join
        "tvd_m":                 None,   # filled after SODIR join
        "depth_top_m":            depth_top,
        "depth_base_m":           depth_base,
        "well_length_m":          round(depth_base - depth_top, 2) if depth_top and depth_base else None,
        "effective_well_length_m": effective_well_length_m,
        "reservoir_depth_m":      depth_top,

        # Reservoir characterisation
        "reservoir_formation":      None,   # filled after stratigraphy join
        "reservoir_lithology":      None,   # filled after stratigraphy join
        "depositional_environment": None,   # filled after stratigraphy join

        # Production history (filled by join_production_status)
        "production_start":    None,
        "field_producing_date": None,
        "field_age_relative_year": None,
        "production_end":      None,   # "ongoing" if still producing at dataset end
        "cumulative_oil_sm3":  None,
        "cumulative_gas_sm3":  None,
    }

    # Petrophysical statistics (Only consider the effective length)
    for col, label in [
        ("permeability_mD",    "perm"),
        ("porosity_effective", "poro_eff"),
        ("porosity_total",     "poro_total"),
        ("water_saturation",   "water_sat"),
    ]:
        if col in curves.columns:
            series = curves[col].dropna().astype(float)
            if "pay_flag" in curves.columns:
                pay = pd.to_numeric(curves["pay_flag"], errors="coerce")
                pay_index = pay[pay == 1].index
                series = series.loc[series.index.intersection(pay_index)]
            row[f"{label}_avg"] = round(series.mean(), 4) if len(series) else None
            row[f"{label}_min"] = round(series.min(), 4)  if len(series) else None
            row[f"{label}_max"] = round(series.max(), 4)  if len(series) else None

    # KH (permeability-thickness product, mD·m)
    if "kh_mDm" in curves.columns:
        # LAS file already has a KH curve — use directly
        kh = curves["kh_mDm"].dropna().astype(float)
        row["kh_sum"] = round(kh.sum(), 4) if len(kh) else None
        row["kh_avg"] = round(kh.mean(), 4) if len(kh) else None
        row["kh_min"] = round(kh.min(), 4) if len(kh) else None
        row["kh_max"] = round(kh.max(), 4) if len(kh) else None
    elif "permeability_mD" in curves.columns and len(depth_index) > 1:
        # Calculate per-sample: kh_i = perm_i × step_m
        perm = curves["permeability_mD"].dropna().astype(float)
        if "pay_flag" in curves.columns:
            pay = pd.to_numeric(curves["pay_flag"], errors="coerce")
            pay_perm_index = pay[pay == 1].index
            perm = perm.loc[perm.index.intersection(pay_perm_index)]
        if len(perm):
            kh_per_sample = perm * step_m
            row["kh_sum"] = round(kh_per_sample.sum(), 4)
            row["kh_avg"] = round(kh_per_sample.mean(), 4)
            row["kh_min"] = round(kh_per_sample.min(), 4)
            row["kh_max"] = round(kh_per_sample.max(), 4)
        else:
            row["kh_sum"] = None
            row["kh_avg"] = None
            row["kh_min"] = None
            row["kh_max"] = None
    else:
        row["kh_sum"] = None
        row["kh_avg"] = None
        row["kh_min"] = None
        row["kh_max"] = None

    # Provenance
    row["source_las"]                = header.get("source_file")
    row["source_sodir_wellbores"]    = None  # filled after SODIR join
    row["source_sodir_stratigraphy"] = None  # filled after stratigraphy join

    return row


def write_metadata(rows: list, output_path: Path) -> None:
    """
    Write a list of well summary dicts to a CSV file.

    Parameters
    ----------
    rows : list of dicts
        One dict per well, e.g. from summarize_well().
    output_path : Path
        Destination CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)

    # Keep field age context columns together for easier manual review.
    preferred_cols = [
        "field", "well_name", "npdid", "main_area",
        "purpose", "status", "content", "orientation",
        "well_completion_type", "recovery_strategy", "notes",
        "well_md_m", "tvd_m", "depth_top_m", "depth_base_m",
        "well_length_m", "effective_well_length_m", "reservoir_depth_m",
        "reservoir_formation", "reservoir_lithology", "depositional_environment",
        "production_start", "field_producing_date", "field_age_relative_year", "production_end",
        "cumulative_oil_sm3", "cumulative_gas_sm3",
        "perm_avg", "perm_min", "perm_max",
        "poro_eff_avg", "poro_eff_min", "poro_eff_max",
        "poro_total_avg", "poro_total_min", "poro_total_max",
        "water_sat_avg", "water_sat_min", "water_sat_max",
        "kh_sum", "kh_avg", "kh_min", "kh_max",
        "source_las", "source_sodir_wellbores", "source_sodir_stratigraphy",
    ]
    ordered = [c for c in preferred_cols if c in df.columns]
    remainder = [c for c in df.columns if c not in ordered]
    df = df[ordered + remainder]

    if "field_age_relative_year" in df.columns:
        df["field_age_relative_year"] = pd.to_numeric(
            df["field_age_relative_year"], errors="coerce"
        ).astype("Int64")

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} wells → {output_path}")
