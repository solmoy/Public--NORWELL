"""
Extend cumulative production data for closed/plugged/junked wells.

This script:
1. Identifies the well with the longest production history (reference max months)
2. For wells with status "PLUGGED", "CLOSED", or "JUNKED", extends production
   with zero values up to the max month
3. Flags extended values with an "is_extension" column for identification
4. Preserves cumulative production as flat for closed wells
"""

from pathlib import Path

import pandas as pd

# Configuration
DEFAULT_PROD_FILE = Path("norwell_data/processed/master_production_monthly.csv")
DEFAULT_SODIR_FILE = Path("norwell_data/raw/reference/sodir_development_wellbores.csv")
DEFAULT_OUTPUT_FILE = Path("norwell_data/processed/master_production_monthly_extended.csv")

# Statuses to extend (wells that are permanently closed)
CLOSE_STATUSES = {"PLUGGED", "CLOSED", "JUNKED", "P&A"}

_QC_FLAG_COLUMNS = [
    "qc_flag_operation_days_out_of_range",
    "qc_flag_negative_volume",
    "qc_redflag_impossible_volume",
    "qc_flag_daily_rate_above_limit",
    "qc_flag_content_zero_lifetime",
    "qc_flag_any",
]

_RATE_COLUMNS = [
    "oil_rate_sm3_per_day",
    "gas_rate_sm3_per_day",
    "water_rate_sm3_per_day",
]

_ZERO_COLUMNS = [
    "oil_sm3",
    "gas_sm3",
    "water_sm3",
    "condensate_sm3",
    "operation_days",
]


def _log(msg: str, verbose: bool) -> None:
    if verbose:
        print(msg)


def _build_status_map(sodir: pd.DataFrame) -> dict:
    if "wlbWellboreName" not in sodir.columns or "wlbStatus" not in sodir.columns:
        return {}
    sodir_clean = sodir.dropna(subset=["wlbWellboreName"]).copy()
    sodir_clean["wlbWellboreName"] = sodir_clean["wlbWellboreName"].astype(str).str.strip()
    return (
        sodir_clean
        .drop_duplicates("wlbWellboreName")
        .set_index("wlbWellboreName")["wlbStatus"]
        .to_dict()
    )


def extend_cumulative_production(
    prod: pd.DataFrame,
    sodir: pd.DataFrame,
    close_statuses: set[str] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    if prod is None or prod.empty:
        return prod.copy()

    df = prod.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if "well_name" not in df.columns:
        raise ValueError("prod must contain a well_name column")

    if "is_extension" in df.columns:
        df = df[~df["is_extension"].fillna(False)].copy()
    df["is_extension"] = False

    status_map = _build_status_map(sodir)
    if "wellbore_status" in df.columns:
        missing = df["wellbore_status"].isna()
        df.loc[missing, "wellbore_status"] = df.loc[missing, "well_name"].map(status_map)
    else:
        df["wellbore_status"] = df["well_name"].map(status_map)

    counts = df.dropna(subset=["well_name"]).groupby("well_name").size()
    if counts.empty:
        return df
    max_months = int(counts.max())
    longest_well = counts.idxmax()

    _log("=" * 80, verbose)
    _log("CUMULATIVE PRODUCTION EXTENSION FOR CLOSED WELLS", verbose)
    _log("=" * 80, verbose)
    _log(f"Production records: {len(df):,}", verbose)
    _log(f"Unique wells: {df['well_name'].nunique():,}", verbose)
    _log(f"Reference well: {longest_well}", verbose)
    _log(f"Maximum months: {max_months}", verbose)
    if "date" in df.columns:
        _log(f"Date range: {df['date'].min()} to {df['date'].max()}", verbose)

    close_set = {s.upper() for s in (close_statuses or CLOSE_STATUSES)}
    wells_with_status = (
        df[["well_name", "wellbore_status"]]
        .dropna(subset=["well_name", "wellbore_status"])
        .drop_duplicates()
    )
    close_mask = wells_with_status["wellbore_status"].astype(str).str.upper().isin(close_set)
    close_wells = wells_with_status.loc[close_mask, "well_name"].unique()

    _log(f"Wells to extend: {len(close_wells):,}", verbose)
    if len(close_wells) == 0:
        return df

    extension_records: list[dict] = []

    for well in close_wells:
        well_data = df[df["well_name"] == well].sort_values("date")
        if well_data.empty:
            continue

        last_record = well_data.iloc[-1]
        last_date = pd.to_datetime(last_record.get("date"), errors="coerce")
        if pd.isna(last_date):
            continue

        months_to_add = max_months - len(well_data)
        if months_to_add <= 0:
            continue

        current_date = last_date
        for _ in range(months_to_add):
            current_date = (current_date + pd.DateOffset(months=1)).replace(day=1)

            record = last_record.to_dict()
            if "year" in df.columns:
                record["year"] = current_date.year
            if "month" in df.columns:
                record["month"] = current_date.month
            record["date"] = current_date

            for col in _ZERO_COLUMNS:
                if col in df.columns:
                    record[col] = 0.0

            if "well_status" in df.columns:
                record["well_status"] = "closed_extension"
            record["is_extension"] = True

            for col in _RATE_COLUMNS:
                if col in df.columns:
                    record[col] = 0.0

            for col in _QC_FLAG_COLUMNS:
                if col in df.columns:
                    record[col] = False
            if "qc_redflag_impossible_columns" in df.columns:
                record["qc_redflag_impossible_columns"] = pd.NA

            extension_records.append(record)

    _log(f"Extension records created: {len(extension_records):,}", verbose)
    if extension_records:
        extensions_df = pd.DataFrame(extension_records)
        df = pd.concat([df, extensions_df], ignore_index=True, sort=False)

    if "wellbore_status" in df.columns:
        df["wellbore_status"] = df["wellbore_status"].fillna("UNKNOWN")
    df["is_extension"] = df["is_extension"].fillna(False)

    return df.sort_values(["well_name", "date"]).reset_index(drop=True)


def main() -> None:
    prod = pd.read_csv(DEFAULT_PROD_FILE, dtype={"npdid": str}, low_memory=False)
    sodir = pd.read_csv(DEFAULT_SODIR_FILE)

    extended = extend_cumulative_production(prod, sodir, verbose=True)
    DEFAULT_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    extended.to_csv(DEFAULT_OUTPUT_FILE, index=False)
    print(f"Saved extended production → {DEFAULT_OUTPUT_FILE}")


if __name__ == "__main__":
    main()
