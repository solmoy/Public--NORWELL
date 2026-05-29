import re

import pandas as pd

SODIR_WELLBORES_FILE      = "sodir_development_wellbores.csv"
SODIR_FIELD_STATUS_FILE   = "sodir_field_status.csv"
FIELD_RESERVOIR_FILE      = "field_reservoir_properties.csv"
WELL_OVERRIDES_FILE       = "well_overrides.csv"


def _classify_orientation(md: object, tvd: object) -> "str | None":
    """
    Classify wellbore orientation from MD and TVD (First version, will be replaced when better method is available).

    Uses ratio: (md - tvd) / md
      - < 0.02: vertical
      - 0.02 to 0.2: deviated
      - > 0.2: horizontal
    """
    if md is None or tvd is None:
        return None

    md_val = pd.to_numeric(md, errors="coerce")
    tvd_val = pd.to_numeric(tvd, errors="coerce")
    if pd.isna(md_val) or pd.isna(tvd_val) or md_val <= 0:
        return None

    ratio = (md_val - tvd_val) / md_val
    if pd.isna(ratio):
        return None

    if ratio < 0.02:
        return "vertical"
    if ratio <= 0.2:
        return "deviated"
    return "horizontal"


def _normalise_well_name(name: str) -> str:
    """
    Reduce a well name to its bare block/well form for fuzzy matching.

    Handles two common mismatches between LAS headers and SODIR:
      1. Leading country prefix:  NO_6406/2-R-1_H  →  6406/2-R-1
      2. Trailing wellbore type:  6406/2-R-1 H     →  6406/2-R-1
                                  6406/2-R-1 AH
                                  6406/2-R-1 T2H
                                  6406/2-R-1 HT2
    """
    # Strip leading 2-letter country code + underscore (e.g. NO_, UK_, DK_)
    name = re.sub(r'^[A-Z]{2}_', '', name.strip())
    # Strip trailing separator + wellbore-type suffix ending in H
    # Covers: H, AH, T2H, Y1H, HT2, HY1, AT2H, etc.
    name = re.sub(r'[\s_]+[A-Z0-9]*H[A-Z0-9]*\d*$', '', name, flags=re.IGNORECASE)
    return name.strip()


def join_wellbore_info(rows: list, sodir_wellbores: pd.DataFrame) -> list:
    """
    Enrich metadata rows with wellbore info from SODIR.

    Joins on well_name. Fills: npdid, purpose, status, content, well_md_m.
    Sets source_sodir_wellbores to the filename if matched, else leaves None.

    Matching is two-step:
      1. Exact match on wlbWellboreName (fast path, works for Maria-style names).
      2. Normalised fallback via _normalise_well_name() (handles Kristin-style
         names where the LAS WELL mnemonic omits the trailing ' H' suffix, or
         includes a country prefix like 'NO_').

    Parameters
    ----------
    rows : list of dicts
        Output of summarize_well() — one dict per well.
    sodir_wellbores : pd.DataFrame
        Loaded sodir_development_wellbores.csv.

    Returns
    -------
    Same list of dicts, enriched in-place.
    """
    sodir = sodir_wellbores.copy()
    sodir["wlbWellboreName"] = sodir["wlbWellboreName"].str.strip()

    # Build a normalised-name → first matching row lookup for the fallback
    sodir["_norm"] = sodir["wlbWellboreName"].apply(_normalise_well_name)
    norm_lookup = sodir.drop_duplicates("_norm").set_index("_norm")

    for row in rows:
        well_name = (row.get("well_name") or "").strip()
        if not well_name:
            continue

        # Step 1: exact match
        match = sodir[sodir["wlbWellboreName"] == well_name]

        # Step 2: normalised fallback
        if match.empty:
            norm = _normalise_well_name(well_name)
            if norm in norm_lookup.index:
                match = norm_lookup.loc[[norm]]

        if match.empty:
            continue

        hit = match.iloc[0]
        row["npdid"]   = hit.get("wlbNpdidWellbore")
        row["purpose"] = hit.get("wlbPurpose")
        row["status"]  = hit.get("wlbStatus")
        row["content"] = hit.get("wlbContent")
        row["well_md_m"] = hit.get("wlbTotalDepth")
        row["tvd_m"] = hit.get("wlbFinalVerticalDepth")
        row["orientation"] = _classify_orientation(row.get("well_md_m"), row.get("tvd_m"))
        row["main_area"]      = hit.get("wlbMainArea")
        row["operator"]       = hit.get("wlbDrillingOperator")
        row["entry_date"]     = hit.get("wlbEntryPreDrillDate")
        row["completion_date"] = hit.get("wlbCompletionDate")
        row["water_depth_m"]  = hit.get("wlbWaterDepth")
        # Fill field from SODIR if not already set from LAS header
        if not row.get("field"):
            row["field"] = hit.get("wlbField")

        row["source_sodir_wellbores"] = SODIR_WELLBORES_FILE

    return rows


def _extract_paragraph(description: str, heading: str) -> "str | None":
    """
    Pull out a named paragraph from a SODIR formation description.
    Returns the full paragraph text, or None if not found.
    """
    if not isinstance(description, str):
        return None
    match = re.search(
        rf"{re.escape(heading)}\s*[\r\n]+(.*?)(?:\r?\n\r?\n|\Z)",
        description,
        re.DOTALL,
    )
    if not match:
        return None
    return match.group(1).replace("\r", "").replace("\n", " ").strip()


def _extract_lithology(description: str) -> "str | None":
    """
    Pull out the Lithology paragraph from a SODIR formation description.
    Returns the first sentence of that paragraph, or None if not found.
    """
    text = _extract_paragraph(description, "Lithology")
    if not text:
        return None
    sentence = re.split(r"(?<=[.!?])\s", text)[0]
    return sentence if sentence else None


def _extract_depositional_env(description: str) -> "str | None":
    """
    Pull out the Depositional environment paragraph from a SODIR formation
    description. Returns the full paragraph text, or None if not found.
    """
    return _extract_paragraph(description, "Depositional environment")


def join_stratigraphy(
    rows: list,
    sodir_strat_wellbore: pd.DataFrame,
    sodir_strat_overview: pd.DataFrame,
) -> list:
    """
    Enrich metadata rows with reservoir formation and lithology from SODIR.

    Two-tier matching strategy:

    Tier 1 — depth-overlap (accurate, requires LAS depth data):
      Finds the formation (lsuLevel == FORMATION) in sodir_stratigraphy_wellbore
      that overlaps most with the known reservoir depth interval (depth_top_m to
      depth_base_m). Only possible for wells that have LAS curve data.

    Tier 2 — thickest-formation fallback (approximate, no depth data needed):
      For wells without depth data (stub/production-only rows), picks the
      FORMATION with the largest thickness (lsuBottomDepth - lsuTopDepth) as
      a proxy for the dominant reservoir. This is a coarse approximation —
      the thickest logged formation is not always the producing reservoir.
      Flagged in source_sodir_stratigraphy with "(thickest-formation fallback)".

    NOTE: The thickest-formation fallback is a known limitation. Future work
    should replace it with a more reliable method, for example using completion
    intervals, perforation depths, or an expanded field_reservoir_properties.csv
    to assign formations at field level with domain knowledge.

    Fills: reservoir_formation, reservoir_lithology, depositional_environment,
           source_sodir_stratigraphy.

    Parameters
    ----------
    rows : list of dicts
        Output of join_wellbore_info() — one dict per well.
    sodir_strat_wellbore : pd.DataFrame
        Loaded sodir_stratigraphy_wellbore.csv.
    sodir_strat_overview : pd.DataFrame
        Loaded sodir_stratigraphy_overview.csv.

    Returns
    -------
    Same list of dicts, enriched in-place.
    """
    if sodir_strat_wellbore.empty or sodir_strat_overview.empty:
        return rows

    strat_wb = sodir_strat_wellbore.copy()
    strat_wb["wlbName"] = strat_wb["wlbName"].str.strip()
    strat_wb["_norm"]   = strat_wb["wlbName"].apply(_normalise_well_name)

    strat_ov = sodir_strat_overview.copy()
    strat_ov["lsuName"] = strat_ov["lsuName"].str.strip()

    for row in rows:
        well_name  = (row.get("well_name") or "").strip()
        depth_top  = row.get("depth_top_m")
        depth_base = row.get("depth_base_m")

        if not well_name:
            continue

        # Filter to formations for this well — exact match first, then normalised
        well_strat = strat_wb[
            (strat_wb["wlbName"] == well_name) &
            (strat_wb["lsuLevel"] == "FORMATION")
        ]
        if well_strat.empty:
            norm = _normalise_well_name(well_name)
            well_strat = strat_wb[
                (strat_wb["_norm"] == norm) &
                (strat_wb["lsuLevel"] == "FORMATION")
            ]

        if well_strat.empty:
            continue

        # ── Tier 1: depth-overlap match (accurate) ───────────────────────────
        if depth_top is not None and depth_base is not None:
            overlap = well_strat.apply(
                lambda r: min(r["lsuBottomDepth"], depth_base) - max(r["lsuTopDepth"], depth_top),
                axis=1,
            )
            best_idx = overlap.idxmax()
            if overlap[best_idx] <= 0:
                continue
            formation_name = well_strat.loc[best_idx, "lsuName"]
            source_suffix  = ""

        # ── Tier 2: thickest-formation fallback (approximate) ────────────────
        else:
            well_strat = well_strat.copy()
            well_strat["_thickness"] = (
                well_strat["lsuBottomDepth"] - well_strat["lsuTopDepth"]
            )
            best_idx = well_strat["_thickness"].idxmax()
            formation_name = well_strat.loc[best_idx, "lsuName"]
            source_suffix  = " (thickest-formation fallback)"

        row["reservoir_formation"] = formation_name

        # Look up lithology from the overview
        overview_match = strat_ov[strat_ov["lsuName"] == formation_name]
        if not overview_match.empty:
            description = overview_match.iloc[0].get("lsuDescription")
            row["reservoir_lithology"]      = _extract_lithology(description)
            row["depositional_environment"] = _extract_depositional_env(description)

        row["source_sodir_stratigraphy"] = (
            f"sodir_stratigraphy_wellbore.csv + sodir_stratigraphy_overview.csv{source_suffix}"
        )

    return rows


def join_overrides(rows: list, well_overrides: pd.DataFrame) -> list:
    """
    Apply manual notes from well_overrides.csv.

    Populates the notes column with free-text flags for any well listed
    in the overrides file (e.g. known data issues, conversion history).
    Status is now derived from production data via join_production_status().

    Parameters
    ----------
    rows : list of dicts
        Metadata rows, one per well.
    well_overrides : pd.DataFrame
        Loaded well_overrides.csv. Must have columns: well_name, notes.

    Returns
    -------
    Same list of dicts, enriched in-place.
    """
    well_overrides = well_overrides.copy()
    well_overrides["well_name"] = well_overrides["well_name"].str.strip()

    for row in rows:
        well_name = (row.get("well_name") or "").strip()
        match = well_overrides[well_overrides["well_name"] == well_name]

        if match.empty:
            continue

        hit = match.iloc[0]
        notes = hit.get("notes")
        if pd.notna(notes) and str(notes).strip():
            existing = row.get("notes") or ""
            row["notes"] = (existing + " " + str(notes).strip()).strip()

    return rows


def join_field_reservoir(rows: list, field_reservoir: pd.DataFrame) -> list:
    """
    Enrich metadata rows with reservoir formation and lithology from
    the manually curated field_reservoir_properties.csv.

    Joins on field name. Fills: reservoir_formation, reservoir_lithology.
    Only fills columns that are still None (does not overwrite existing values).

    Parameters
    ----------
    rows : list of dicts
        Metadata rows, one per well.
    field_reservoir : pd.DataFrame
        Loaded field_reservoir_properties.csv.

    Returns
    -------
    Same list of dicts, enriched in-place.
    """
    field_reservoir = field_reservoir.copy()
    field_reservoir["field"] = field_reservoir["field"].str.strip().str.lower()

    for row in rows:
        raw_field = row.get("field")
        field = str(raw_field).strip().lower() if raw_field and raw_field == raw_field else ""
        match = field_reservoir[field_reservoir["field"] == field]

        if match.empty:
            continue

        hit = match.iloc[0]

        if row.get("reservoir_formation") is None:
            row["reservoir_formation"] = hit.get("reservoir_formation")

        if row.get("reservoir_lithology") is None:
            row["reservoir_lithology"] = hit.get("lithology")

        if row.get("depositional_environment") is None:
            row["depositional_environment"] = hit.get("depositional_environment")

        if row.get("source_sodir_stratigraphy") is None:
            row["source_sodir_stratigraphy"] = FIELD_RESERVOIR_FILE

    return rows


def _normalise_field_name(name: object) -> str:
    if name is None or pd.isna(name):
        return ""
    return str(name).strip().lower()


def _parse_production_start(value: object) -> "pd.Timestamp | None":
    """
    Parse production_start in YYYY-MM format.
    """
    if value is None or pd.isna(value):
        return None
    ts = pd.to_datetime(str(value), format="%Y-%m", errors="coerce")
    return None if pd.isna(ts) else ts


def join_field_producing_date_and_age(rows: list, sodir_field_status: pd.DataFrame) -> list:
    """
    Enrich metadata rows with field-level producing start date and well field age.

    - field_producing_date is the earliest fldStatusFromDate where fldStatus is
      "Producing" for the well's field.
    - field_age_relative_year is floored to whole-year bins from the difference
      between production_start and field_producing_date:
        <1 year -> 0, 1-2 years -> 1, etc.
    """
    status = sodir_field_status.copy()
    status["_field_norm"] = status["fldName"].apply(_normalise_field_name)

    producing = status[
        status["fldStatus"].astype(str).str.strip().str.lower() == "producing"
    ].copy()
    producing["_from_date"] = pd.to_datetime(
        producing["fldStatusFromDate"],
        format="%d.%m.%Y",
        errors="coerce",
    )
    producing = producing[producing["_from_date"].notna()]

    field_start = (
        producing.groupby("_field_norm", as_index=True)["_from_date"]
        .min()
        .to_dict()
    )

    for row in rows:
        field_norm = _normalise_field_name(row.get("field"))
        start = field_start.get(field_norm)

        if start is None or pd.isna(start):
            row["field_producing_date"] = None
            row["field_age_relative_year"] = None
            continue

        row["field_producing_date"] = start.strftime("%Y-%m-%d")

        production_start = _parse_production_start(row.get("production_start"))
        if production_start is None:
            row["field_age_relative_year"] = None
            continue

        months_diff = (production_start.year - start.year) * 12 + (production_start.month - start.month)
        row["field_age_relative_year"] = int(months_diff // 12) if months_diff >= 0 else None

    return rows
