import lasio
import pandas as pd

# Default aliases — used when no curve_aliases.yaml is provided.
_DEFAULT_ALIASES = {
    "PERM":   "permeability_mD",
    "PHIE":   "porosity_effective",
    "PHIT":   "porosity_total",
    "SW":     "water_saturation",
    "KH":     "permeability_mD",
    "KXH":    "permeability_mD",
    "PERMH":  "permeability_mD",
    "PERM_H": "permeability_mD",
    "K_H":    "permeability_mD",
    "PAYFLAG": "pay_flag",
    "PayFlag": "pay_flag",
    "NETPAY":  "pay_flag",
    "NetPay":  "pay_flag",
}


def parse_las_curves(las: lasio.LASFile, aliases: dict = None) -> pd.DataFrame:
    """
    Extract petrophysical curves from a LAS file into a DataFrame.

    Parameters
    ----------
    las : lasio.LASFile
        Loaded LAS file.
    aliases : dict, optional
        Mnemonic → standard column name mapping (e.g. from load_aliases()).
        If None, falls back to built-in defaults.

    Steps applied:
    1. Replace LAS null value (e.g. -999.0) with NaN.
    2. Filter to reservoir intervals using RESFLAG > 0 (if present).
    3. Drop physically impossible permeability values (<= 0).
    4. Return only recognised curves that exist in the file.

    For standard names that map to multiple mnemonics (e.g. permeability_mD),
    the first matching mnemonic wins.

    Returns a DataFrame indexed by depth_m.
    """
    if aliases is None:
        aliases = _DEFAULT_ALIASES

    df = las.df()
    df.index.name = "depth_m"

    # Replace LAS null sentinel with NaN
    null_value = las.well["NULL"].value
    df.replace(null_value, pd.NA, inplace=True)

    # Filter to reservoir intervals only (RESFLAG > 0, if present)
    if "RESFLAG" in df.columns:
        df = df[df["RESFLAG"] > 0]

    # Match LAS columns to standard names via aliases.
    # For each standard name, only keep the first matching mnemonic.
    seen_standard = set()
    present = {}
    for mnem, standard_name in aliases.items():
        if mnem in df.columns and standard_name not in seen_standard:
            present[mnem] = standard_name
            seen_standard.add(standard_name)

    df = df[list(present.keys())].rename(columns=present)

    # Drop physically impossible permeability (<= 0)
    if "permeability_mD" in df.columns:
        df.loc[df["permeability_mD"] <= 0, "permeability_mD"] = pd.NA

    # Fallback: if effective porosity was not resolved but total porosity was,
    # use total porosity as a proxy for effective porosity so both columns are
    # always present in the output (e.g. Kristin files that only have PHIT).
    if "porosity_effective" not in df.columns and "porosity_total" in df.columns:
        df["porosity_effective"] = df["porosity_total"]

    return df
