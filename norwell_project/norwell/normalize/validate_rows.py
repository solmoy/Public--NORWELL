import pandas as pd

# Rows must have at least one valid value in these columns to be kept.
# clay_volume is excluded — it is present even outside the reservoir interval.
KEY_CURVES = ["permeability_mD", "porosity_effective", "porosity_total", "water_saturation"]


def drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where all key petrophysical curves are NaN.

    Uses KEY_CURVES as the subset — a row is kept only if at least
    one of those columns has a valid value.
    """
    subset = [col for col in KEY_CURVES if col in df.columns]
    return df.dropna(subset=subset, how="all")


def filter_outliers(df: pd.DataFrame, ranges: dict, lithology: "str | None" = None) -> pd.DataFrame:
    """
    Remove rows with physically unreasonable petrophysical values.

    Values outside the defined min/max bounds for each curve are set to NaN.
    Rows that then have all key curves as NaN are dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Curve data from parse_las_curves(), already cleaned by drop_empty_rows().
    ranges : dict
        Loaded from petrophysical_ranges.yaml. Structure:
            { "sandstone": { "permeability_mD": { "min": 0.001, "max": 5000, ... }, ... }, ... }
    lithology : str or None
        Reservoir lithology (e.g. "sandstone", "shale"). If None or not found
        in ranges, the "default" section is used.

    Returns
    -------
    pd.DataFrame with out-of-range values replaced by NaN and empty rows dropped.
    """
    df = df.copy()

    # Resolve which lithology section to use
    key = None
    if lithology:
        # Try a case-insensitive substring match (e.g. "Massive sandstone" -> "sandstone")
        lithology_lower = lithology.lower()
        for k in ranges:
            if k != "default" and k in lithology_lower:
                key = k
                break
    if key is None:
        key = "default"

    curve_bounds = ranges.get(key, ranges.get("default", {}))

    for col, bounds in curve_bounds.items():
        if col not in df.columns:
            continue
        lo = bounds.get("min")
        hi = bounds.get("max")
        if lo is not None:
            df.loc[df[col] < lo, col] = pd.NA
        if hi is not None:
            df.loc[df[col] > hi, col] = pd.NA

    # Also explicitly zero-out non-positive permeability (physically impossible)
    if "permeability_mD" in df.columns:
        df.loc[df["permeability_mD"] <= 0, "permeability_mD"] = pd.NA

    # Drop rows where all key curves are now NaN after outlier removal
    return drop_empty_rows(df)
