import pandas as pd
import re

_QC_FLAG_COLUMNS = [
    "qc_flag_operation_days_out_of_range",
    "qc_flag_negative_volume",
    "qc_redflag_impossible_volume",
    "qc_flag_daily_rate_above_limit",
    "qc_flag_content_zero_lifetime",
]

_IMPOSSIBLE_VOLUME_LIMITS_SM3 = {
    "oil_sm3": 1_000_000.0,
    "gas_sm3": 1_000_000_000.0,
    "water_sm3": 5_000_000.0,
    "condensate_sm3": 500_000.0,
}


def _normalise_well_name(name: str) -> str:
    """
    Reduce a well name to its bare block/well form for fuzzy matching.
    Mirrors the matching used in SODIR/production joins.
    """
    name = re.sub(r'^[A-Z]{2}_', '', str(name).strip())
    name = re.sub(r'[\s_]+[A-Z0-9]*H[A-Z0-9]*\d*$', '', name, flags=re.IGNORECASE)
    return name.strip()

def clean_production(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise raw SODIR production data into a clean monthly format.

    Input columns (from SODIR allocated production export):
        name, field, npdId, year, month, operationTime, operationTimeUom,
        wellStatus, oil, oilUom, gas, gasUom, condensate, condensateUom,
        water, waterUom

    Output columns:
        well_name, field, npdid, year, month, date,
        oil_sm3, gas_sm3, water_sm3, condensate_sm3,
        operation_days, well_status

    All volume columns are numeric (coerced, NaN for blanks).
    Rows are sorted by well_name, year, month.
    """
    df = raw.copy()

    # Rename columns to standard names
    rename_map = {
        "name":          "well_name",
        "npdId":         "npdid",
        "oil":           "oil_sm3",
        "gas":           "gas_sm3",
        "water":         "water_sm3",
        "condensate":    "condensate_sm3",
        "operationTime": "operation_days",
        "wellStatus":    "well_status",
    }
    df = df.rename(columns=rename_map)

    # Build date column
    df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))

    # Coerce volume and operation columns to numeric
    for col in ["oil_sm3", "gas_sm3", "water_sm3", "condensate_sm3", "operation_days"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Strip well_name whitespace
    df["well_name"] = df["well_name"].str.strip()

    # Drop unit columns
    unit_cols = [c for c in df.columns if c.endswith("Uom")]
    df = df.drop(columns=unit_cols, errors="ignore")

    # Keep only standard columns
    keep = [
        "well_name", "field", "npdid", "year", "month", "date",
        "oil_sm3", "gas_sm3", "water_sm3", "condensate_sm3",
        "operation_days", "well_status", "content",
    ]
    df = df[[c for c in keep if c in df.columns]]

    return df.sort_values(["well_name", "year", "month"]).reset_index(drop=True)


def add_content_from_sodir(
    production: pd.DataFrame,
    sodir_wellbores: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach SODIR well content to production rows for well-level QC.

    Matching is exact on well_name first, then falls back to a normalized-name
    lookup to handle suffix mismatches like 'HT2' vs 'H'.
    """
    df = production.copy()
    if "well_name" not in df.columns:
        return df

    sodir = sodir_wellbores.copy()
    if "wlbWellboreName" not in sodir.columns or "wlbContent" not in sodir.columns:
        return df

    sodir["wlbWellboreName"] = sodir["wlbWellboreName"].astype(str).str.strip()
    exact = (
        sodir.dropna(subset=["wlbWellboreName"])
        .drop_duplicates("wlbWellboreName")
        .set_index("wlbWellboreName")["wlbContent"]
        .to_dict()
    )
    sodir["_norm"] = sodir["wlbWellboreName"].apply(_normalise_well_name)
    norm = (
        sodir.dropna(subset=["_norm"])
        .drop_duplicates("_norm")
        .set_index("_norm")["wlbContent"]
        .to_dict()
    )

    df["well_name"] = df["well_name"].astype(str).str.strip()
    df["content"] = df["well_name"].map(exact)
    missing = df["content"].isna()
    if missing.any():
        df.loc[missing, "content"] = (
            df.loc[missing, "well_name"]
            .apply(_normalise_well_name)
            .map(norm)
        )
    return df


def add_monthly_qc_flags(
    production: pd.DataFrame,
    daily_rate_limit_sm3_per_day: float = 6000.0,
    impossible_volume_limits_sm3: dict | None = None,
) -> pd.DataFrame:
    """
    Add monthly production QC rates and flags without excluding rows.

    This function only annotates data quality; it never drops wellbores or rows.

    Added daily-rate columns:
        oil_rate_sm3_per_day
        gas_rate_sm3_per_day
        water_rate_sm3_per_day

    Added QC flags:
        qc_flag_operation_days_out_of_range
            operation_days < 0 or operation_days > 31.5
        qc_flag_negative_volume
            any negative volume in oil/gas/water/condensate
        qc_redflag_impossible_volume
            any monthly volume above conservative impossible-volume limits
            (defaults: oil>1,000,000; gas>1,000,000,000; water>5,000,000;
            condensate>500,000 Sm3 per month)
        qc_flag_daily_rate_above_limit
            temporarily disabled (kept for future use)
        qc_flag_content_zero_lifetime
            content indicates a fluid but lifetime production for that fluid
            (or fluid combination) is zero
        qc_flag_any
            True when any QC flag above is True
    """
    df = production.copy()

    op_days = pd.to_numeric(df.get("operation_days"), errors="coerce")

    # Daily rates are undefined when operation_days <= 0.
    for vol_col, rate_col in (
        ("oil_sm3", "oil_rate_sm3_per_day"),
        ("gas_sm3", "gas_rate_sm3_per_day"),
        ("water_sm3", "water_rate_sm3_per_day"),
    ):
        if vol_col in df.columns:
            vol = pd.to_numeric(df[vol_col], errors="coerce").fillna(0)
            df[rate_col] = vol.div(op_days.where(op_days > 0))
        else:
            df[rate_col] = pd.NA

    df["qc_flag_operation_days_out_of_range"] = op_days.lt(0) | op_days.gt(31.5)

    volume_cols = [c for c in ["oil_sm3", "gas_sm3", "water_sm3", "condensate_sm3"] if c in df.columns]
    if volume_cols:
        volumes = df[volume_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
        df["qc_flag_negative_volume"] = volumes.lt(0).any(axis=1)
    else:
        df["qc_flag_negative_volume"] = False

    limits = impossible_volume_limits_sm3 or _IMPOSSIBLE_VOLUME_LIMITS_SM3
    impossible_mask = pd.Series(False, index=df.index)
    impossible_cols = []
    for col, limit in limits.items():
        if col in df.columns:
            over = pd.to_numeric(df[col], errors="coerce") > float(limit)
            impossible_mask = impossible_mask | over
            impossible_cols.append((col, float(limit), over))
    df["qc_redflag_impossible_volume"] = impossible_mask

    # Keep a human-readable explanation of which phase exceeded its limit.
    reason_parts = []
    for col, limit, over in impossible_cols:
        part = pd.Series(pd.NA, index=df.index, dtype="object")
        part.loc[over] = f"{col}>{int(limit)}"
        reason_parts.append(part)
    if reason_parts:
        reasons_df = pd.concat(reason_parts, axis=1)
        df["qc_redflag_impossible_columns"] = reasons_df.apply(
            lambda row: "; ".join([str(v) for v in row.dropna()]) if row.notna().any() else pd.NA,
            axis=1,
        )
    else:
        df["qc_redflag_impossible_columns"] = pd.NA

    # Daily-rate threshold rule is intentionally disabled for now.
    # Keep the logic below commented (instead of deleting) so it can be
    # re-enabled quickly when needed.
    #
    # rate_cols = [
    #     c for c in ["oil_rate_sm3_per_day", "gas_rate_sm3_per_day", "water_rate_sm3_per_day"]
    #     if c in df.columns
    # ]
    # if rate_cols:
    #     df["qc_flag_daily_rate_above_limit"] = df[rate_cols].gt(daily_rate_limit_sm3_per_day).any(axis=1)
    # else:
    #     df["qc_flag_daily_rate_above_limit"] = False
    df["qc_flag_daily_rate_above_limit"] = False

    # Flag wells whose declared content never produces that fluid.
    df["qc_flag_content_zero_lifetime"] = False
    content_col = "content"
    well_col = "well_name" if "well_name" in df.columns else ("name" if "name" in df.columns else None)
    if well_col and content_col in df.columns:
        volume_cols = [
            c for c in ["oil_sm3", "gas_sm3", "condensate_sm3", "water_sm3"] if c in df.columns
        ]
        if volume_cols:
            volumes = df[volume_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
            totals = volumes.groupby(df[well_col]).sum()
            content = df[content_col].fillna("").astype(str).str.upper().str.strip()

            required_any = pd.Series(False, index=df.index)
            total_required = pd.Series(0.0, index=df.index)
            for token, col in (
                ("OIL", "oil_sm3"),
                ("GAS", "gas_sm3"),
                ("CONDENSATE", "condensate_sm3"),
                ("WATER", "water_sm3"),
            ):
                if col not in totals.columns:
                    continue
                mask = content.str.contains(token, na=False)
                if not mask.any():
                    continue
                required_any = required_any | mask
                totals_for_rows = df[well_col].map(totals[col]).fillna(0)
                total_required = total_required + totals_for_rows.where(mask, 0.0)

            df["qc_flag_content_zero_lifetime"] = required_any & total_required.eq(0)

    df["qc_flag_any"] = df[_QC_FLAG_COLUMNS].any(axis=1)
    return df


def summarize_monthly_qc(qc_df: pd.DataFrame) -> dict:
    """Return a compact count summary for monthly QC flags."""
    summary = {
        "rows_total": int(len(qc_df)),
        "rows_flagged_any": int(qc_df["qc_flag_any"].sum()) if "qc_flag_any" in qc_df.columns else 0,
    }
    for col in _QC_FLAG_COLUMNS:
        summary[col] = int(qc_df[col].sum()) if col in qc_df.columns else 0
    return summary


def summarize_flagged_wellbores(qc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize wellbores with any QC-flagged production month.

    Returns one row per well_name with counts per QC rule and a compact reason.
    """
    if "well_name" not in qc_df.columns or "qc_flag_any" not in qc_df.columns:
        return pd.DataFrame(
            columns=[
                "well_name", "field", "flagged_months", "reason",
                "op_days_out_of_range_months", "negative_volume_months",
                "impossible_volume_months", "impossible_volume_detail",
                "daily_rate_above_limit_months",
            ]
        )

    flagged = qc_df[qc_df["qc_flag_any"]].copy()
    if flagged.empty:
        return pd.DataFrame(
            columns=[
                "well_name", "field", "flagged_months", "reason",
                "op_days_out_of_range_months", "negative_volume_months",
                "impossible_volume_months", "impossible_volume_detail",
                "daily_rate_above_limit_months",
            ]
        )

    def _reason(group: pd.DataFrame) -> str:
        reasons = []
        if bool(group["qc_flag_operation_days_out_of_range"].any()):
            reasons.append("operation_days out of range")
        if bool(group["qc_flag_negative_volume"].any()):
            reasons.append("negative volume in oil/gas/water/condensate")
        if bool(group["qc_redflag_impossible_volume"].any()):
            reasons.append("impossible monthly volume")
        if bool(group["qc_flag_daily_rate_above_limit"].any()):
            reasons.append("daily rate above limit")
        if bool(group["qc_flag_content_zero_lifetime"].any()):
            reasons.append("content inconsistent with lifetime production")
        return "; ".join(reasons)

    summary = (
        flagged.groupby("well_name", as_index=False)
        .agg(
            field=("field", "first"),
            flagged_months=("qc_flag_any", "sum"),
            op_days_out_of_range_months=("qc_flag_operation_days_out_of_range", "sum"),
            negative_volume_months=("qc_flag_negative_volume", "sum"),
            impossible_volume_months=("qc_redflag_impossible_volume", "sum"),
            impossible_volume_detail=(
                "qc_redflag_impossible_columns",
                lambda s: "; ".join(sorted({str(v) for v in s.dropna() if str(v).strip()})) or pd.NA,
            ),
            daily_rate_above_limit_months=("qc_flag_daily_rate_above_limit", "sum"),
        )
    )
    reasons = flagged.groupby("well_name").apply(_reason)
    summary["reason"] = summary["well_name"].map(reasons)
    return summary[
        [
            "well_name", "field", "flagged_months", "reason",
            "op_days_out_of_range_months", "negative_volume_months",
            "impossible_volume_months", "impossible_volume_detail",
            "daily_rate_above_limit_months",
        ]
    ].sort_values(["flagged_months", "well_name"], ascending=[False, True]).reset_index(drop=True)


def remove_flagged_wellbores(
    production: pd.DataFrame,
    qc_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove every production row belonging to a well with any QC-flagged month.

    Parameters
    ----------
    production : pd.DataFrame
        Production rows to filter. Typically the cleaned monthly production.
    qc_df : pd.DataFrame or None
        QC-annotated production. When omitted, `production` must already contain
        `qc_flag_any`.

    Returns
    -------
    filtered_production : pd.DataFrame
        Production with all flagged wellbores removed.
    removed_summary : pd.DataFrame
        One row per removed well with removed row counts.
    """
    qc_source = qc_df if qc_df is not None else production
    if "well_name" not in qc_source.columns or "qc_flag_any" not in qc_source.columns:
        raise ValueError("qc_df must contain well_name and qc_flag_any")

    flagged_wells = (
        qc_source.loc[qc_source["qc_flag_any"], "well_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    if not flagged_wells:
        empty = pd.DataFrame(columns=["field", "well_name", "removed_rows"])
        return production.copy().reset_index(drop=True), empty

    filtered = production[~production["well_name"].astype(str).isin(flagged_wells)].copy()
    removed = production[production["well_name"].astype(str).isin(flagged_wells)].copy()
    removed_summary = (
        removed.groupby("well_name", as_index=False)
        .agg(
            field=("field", "first"),
            removed_rows=("well_name", "size"),
        )
        [["field", "well_name", "removed_rows"]]
        .sort_values(["removed_rows", "well_name"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return filtered.reset_index(drop=True), removed_summary


def clean_production_with_qc(
    raw: pd.DataFrame,
    daily_rate_limit_sm3_per_day: float = 6000.0,
    impossible_volume_limits_sm3: dict | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean production and return row-level QC flags plus summary counts.

    Returns
    -------
    qc_df : pd.DataFrame
        Cleaned monthly production with daily rates and QC flags.
    qc_summary : dict
        Counts of each QC flag and total flagged rows.
    """
    cleaned = clean_production(raw)
    qc_df = add_monthly_qc_flags(
        cleaned,
        daily_rate_limit_sm3_per_day=daily_rate_limit_sm3_per_day,
        impossible_volume_limits_sm3=impossible_volume_limits_sm3,
    )
    return qc_df, summarize_monthly_qc(qc_df)
