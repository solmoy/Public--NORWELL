import pandas as pd


def _build_canonical_name_map(well_overrides: pd.DataFrame) -> dict:
    """Return well_name -> canonical_name mappings from the overrides table."""
    if (
        well_overrides is None
        or well_overrides.empty
        or "well_name" not in well_overrides.columns
        or "canonical_name" not in well_overrides.columns
    ):
        return {}

    overrides = well_overrides[["well_name", "canonical_name"]].copy()
    overrides = overrides.dropna(subset=["well_name", "canonical_name"])
    overrides["well_name"] = overrides["well_name"].astype(str).str.strip()
    overrides["canonical_name"] = overrides["canonical_name"].astype(str).str.strip()
    overrides = overrides[overrides["canonical_name"] != ""]
    return dict(zip(overrides["well_name"], overrides["canonical_name"]))


def _canonicalise_well_name(name: object, canonical_map: dict) -> "str | None":
    """Map a raw well name to the project's canonical master-metadata name."""
    if name is None:
        return None
    value = str(name).strip()
    if not value:
        return None
    return canonical_map.get(value, value)


def join_llm_metadata(
    rows: list,
    llm_metadata: pd.DataFrame,
    well_overrides: pd.DataFrame,
) -> list:
    """
    Enrich rows with LLM-extracted formation and completion metadata.

    The LLM file is expected to contain:
      - well_name
      - formation
      - completion_type

    Canonical-name overrides are applied to the LLM well_name before the join so
    sidetrack names like HT2/HT3 can be attached deterministically to the
    corresponding master row name.

    Matching is exact after canonicalisation. Rows with no match in master are
    ignored. Existing master values are overwritten when non-empty LLM values
    are available.
    """
    if llm_metadata is None or llm_metadata.empty:
        return rows

    required_cols = {"well_name", "formation", "completion_type"}
    if not required_cols.issubset(llm_metadata.columns):
        return rows

    canonical_map = _build_canonical_name_map(well_overrides)

    llm = llm_metadata.copy()
    llm["well_name"] = llm["well_name"].apply(
        lambda value: _canonicalise_well_name(value, canonical_map)
    )
    llm["formation"] = llm["formation"].apply(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    llm["completion_type"] = llm["completion_type"].apply(
        lambda value: value.strip() if isinstance(value, str) else value
    )
    llm = llm.dropna(subset=["well_name"])
    llm = llm.drop_duplicates(subset=["well_name"], keep="last")
    llm_lookup = llm.set_index("well_name")[["formation", "completion_type"]]

    for row in rows:
        well_name = (row.get("well_name") or "").strip()
        if not well_name or well_name not in llm_lookup.index:
            continue

        hit = llm_lookup.loc[well_name]
        formation = hit.get("formation")
        completion_type = hit.get("completion_type")

        if isinstance(formation, str) and formation:
            row["reservoir_formation"] = formation
        if isinstance(completion_type, str) and completion_type:
            row["well_completion_type"] = completion_type

    return rows
