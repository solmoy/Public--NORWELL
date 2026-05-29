import re

import pandas as pd


def _normalise_well_name(name: str) -> str:
    """
    Reduce a well name to its bare block/well form for fuzzy matching.
    Mirrors the logic in join_sodir._normalise_well_name.

    Examples:
        NO_6406/2-R-1_H  →  6406/2-R-1
        6406/2-R-1 HT2   →  6406/2-R-1
        6406/2-R-1 H     →  6406/2-R-1
    """
    name = re.sub(r'^[A-Z]{2}_', '', name.strip())
    name = re.sub(r'[\s_]+[A-Z0-9]*H[A-Z0-9]*\d*$', '', name, flags=re.IGNORECASE)
    return name.strip()


# SODIR statuses that definitively mean a well is no longer active.
# These always take precedence over the production-derived status.
_TERMINAL_SODIR_STATUSES = {"PLUGGED", "P&A", "CLOSED", "JUNKED", "SUSPENDED"}


def join_production_status(rows: list, production: pd.DataFrame) -> list:
    """
    Derive well status from actual production data and enrich metadata rows.

    Status resolution logic:
    - If the SODIR-derived status is a terminal status (PLUGGED, P&A, CLOSED,
      JUNKED, SUSPENDED) it is kept as-is. These wells are definitively inactive
      regardless of what appears in the production history.
    - Otherwise status is derived from actual production data:
        - Any liquid production (oil or condensate) > 0 → PRODUCING
        - Water production but no liquid → INJECTING
    - Adds production_start, production_end (or "ongoing"), cumulative_oil_sm3,
      and cumulative_gas_sm3 columns.

    Well name matching is two-step:
      1. Exact match on well_name (fast path).
      2. Normalised fallback via _normalise_well_name() for names that differ
         between LAS headers and production CSVs (e.g. "6406/2-R-1 HT2" vs
         "6406/2-R-1 H").

    production_end is set to "ongoing" when a well's last liquid date equals the
    latest date recorded across all wells in the dataset.

    Parameters
    ----------
    rows : list of dicts
        Metadata rows, one per well.
    production : pd.DataFrame
        Raw or cleaned monthly production data. Must have columns:
        well_name (or name), date (or year+month), oil. Gas and condensate
        columns are optional but used when present.

    Returns
    -------
    Same list of dicts, enriched in-place.
    """
    production = production.copy()

    # Handle both raw ("name") and cleaned ("well_name") column names
    if "name" in production.columns and "well_name" not in production.columns:
        production = production.rename(columns={"name": "well_name"})

    # Handle both raw ("oil") and cleaned ("oil_sm3") column names
    for raw, clean in (("oil", "oil_sm3"), ("gas", "gas_sm3"),
                       ("water", "water_sm3"), ("condensate", "condensate_sm3")):
        if clean in production.columns and raw not in production.columns:
            production = production.rename(columns={clean: raw})

    # Coerce volume columns to numeric — raw CSVs may have blank strings
    for col in ("oil", "gas", "water", "condensate"):
        if col in production.columns:
            production[col] = pd.to_numeric(production[col], errors="coerce").fillna(0)

    # Combined liquid column: oil + condensate.
    # For gas/condensate fields (e.g. Kristin) the oil column is zero but
    # condensate carries the liquid production.
    if "condensate" in production.columns:
        production["_liquid"] = production["oil"] + production["condensate"]
    else:
        production["_liquid"] = production["oil"]

    # Build date column from year + month if not already present
    if "date" not in production.columns:
        production["date"] = pd.to_datetime(
            production[["year", "month"]].assign(day=1)
        )
    else:
        production["date"] = pd.to_datetime(production["date"])

    # Latest date in the entire dataset — used to detect ongoing production
    dataset_end = production["date"].max()

    has_gas_col  = "gas"  in production.columns
    has_cond_col = "condensate" in production.columns

    # Normalised-name lookup for the fallback match
    production["_norm"] = production["well_name"].apply(_normalise_well_name)

    for row in rows:
        well_name = (row.get("well_name") or "").strip()

        # Step 1: exact match
        well_prod = production[production["well_name"] == well_name]

        # Step 2: normalised fallback
        if well_prod.empty:
            norm = _normalise_well_name(well_name)
            well_prod = production[production["_norm"] == norm]

        if well_prod.empty:
            continue

        liq_prod = well_prod[well_prod["_liquid"] > 0]
        has_liq  = len(liq_prod) > 0

        # Always fill production volumes and dates regardless of status
        if has_liq:
            row["production_start"] = liq_prod["date"].min().strftime("%Y-%m")
            last_liq_date = liq_prod["date"].max()
            row["production_end"] = (
                "ongoing" if last_liq_date == dataset_end
                else last_liq_date.strftime("%Y-%m")
            )
            oil_total = int(well_prod["oil"].sum())
            row["cumulative_oil_sm3"] = (
                oil_total if oil_total > 0
                else int(liq_prod["_liquid"].sum())
            )
        else:
            row["production_start"]   = None
            row["production_end"]     = None
            row["cumulative_oil_sm3"] = 0

        if has_gas_col:
            gas_prod = well_prod[well_prod["gas"] > 0]
            row["cumulative_gas_sm3"] = int(gas_prod["gas"].sum()) if len(gas_prod) else 0
        else:
            row["cumulative_gas_sm3"] = None

        # Status resolution: terminal SODIR statuses always win
        raw_status = row.get("status")
        sodir_status = raw_status.strip().upper() if isinstance(raw_status, str) else ""
        if sodir_status in _TERMINAL_SODIR_STATUSES:
            # Keep the SODIR status — well is definitively inactive
            pass
        else:
            # Derive from production data
            derived_status = "PRODUCING" if has_liq else "INJECTING"
            row["status"] = derived_status

    return rows
