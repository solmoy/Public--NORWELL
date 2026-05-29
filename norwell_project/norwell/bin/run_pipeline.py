#!/usr/bin/env python3
"""
norwell metadata extraction pipeline.

Builds master_metadata.csv, master_production_monthly.csv, and
master_production_monthly_extended.csv covering all NCS production wells.
LAS files in raw/metadata/{field}/las/ enrich wells with petrophysical
statistics; all remaining NCS wells receive stub rows from SODIR and
production data.

Usage (from norwell_project/ root):

    python -m norwell.bin.run_pipeline
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from norwell.normalize.extend_cumulative_production import extend_cumulative_production

from norwell.input.read_las import read_las
from norwell.input.read_tables import read_csv, load_ranges, load_aliases, load_categories, normalise_by_keywords
from norwell.parse.las_header import parse_las_header
from norwell.parse.las_curves import parse_las_curves
from norwell.normalize.validate_rows import drop_empty_rows, filter_outliers
from norwell.normalize.join_sodir import (
    join_wellbore_info,
    join_stratigraphy,
    join_field_reservoir,
    join_field_producing_date_and_age,
    join_overrides,
)
from norwell.normalize.join_llm import join_llm_metadata
from norwell.normalize.join_production import join_production_status
from norwell.normalize.clean_production import (
    clean_production,
    clean_production_with_qc,
    add_content_from_sodir,
    summarize_flagged_wellbores,
    remove_flagged_wellbores,
)
from norwell.output.write_metadata import summarize_well, write_metadata

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
_PROJECT_DIR    = Path(__file__).resolve().parents[2]
_PLAYGROUND_DIR = _PROJECT_DIR.parent

DEFAULT_DATA_DIR   = _PLAYGROUND_DIR / "norwell_data"
DEFAULT_CONFIG     = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/petrophysical_ranges.yaml"
)
DEFAULT_ALIASES    = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/curve_aliases.yaml"
)
DEFAULT_OUTPUT_DIR = _PLAYGROUND_DIR / "norwell_data" / "processed"
DEFAULT_LLM_METADATA = DEFAULT_OUTPUT_DIR / "metadata_llm.csv"

_DEFAULT_FIELD_RESERVOIR = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/field_reservoir_properties.csv"
)
_DEFAULT_WELL_OVERRIDES = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/well_overrides.csv"
)
_DEFAULT_LITHOLOGY_CATS = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/lithology_categories.yaml"
)
_DEFAULT_ENVIRONMENT_CATS = (
    _PROJECT_DIR
    / "examples/02_metadata_extraction/config/environment_categories.yaml"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build master_metadata.csv, master_production_monthly.csv, and "
            "master_production_monthly_extended.csv covering all NCS production wells."
        )
    )
    p.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help=f"Root data directory (default: {DEFAULT_DATA_DIR})",
    )
    p.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help=f"petrophysical_ranges.yaml path (default: {DEFAULT_CONFIG})",
    )
    p.add_argument(
        "--aliases", type=Path, default=DEFAULT_ALIASES,
        help=f"curve_aliases.yaml path (default: {DEFAULT_ALIASES})",
    )
    p.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    p.add_argument(
        "--llm-metadata-csv", type=Path, default=DEFAULT_LLM_METADATA,
        help=f"Processed metadata_llm.csv path (default: {DEFAULT_LLM_METADATA})",
    )
    return p.parse_args()


def _empty_stub(well_name: str, field: str) -> dict:
    """Return a skeleton metadata row with all petrophysics set to None."""
    return {
        "field":     field,
        "well_name": well_name,
        "npdid":     None,
        "main_area": None,
        "purpose":              None,
        "status":               None,
        "content":              None,
        "orientation":          None,
        "well_completion_type": None,
        "recovery_strategy":    None,
        "notes":                None,
        "well_md_m":               None,
        "tvd_m":                   None,
        "depth_top_m":             None,
        "depth_base_m":            None,
        "well_length_m":           None,
        "effective_well_length_m": None,
        "reservoir_depth_m":       None,
        "reservoir_formation":      None,
        "reservoir_lithology":      None,
        "depositional_environment": None,
        "production_start":   None,
        "field_producing_date": None,
        "field_age_relative_year": None,
        "production_end":     None,
        "cumulative_oil_sm3": None,
        "cumulative_gas_sm3": None,
        "perm_avg":       None, "perm_min":       None, "perm_max":       None,
        "poro_eff_avg":   None, "poro_eff_min":   None, "poro_eff_max":   None,
        "poro_total_avg": None, "poro_total_min": None, "poro_total_max": None,
        "water_sat_avg":  None, "water_sat_min":  None, "water_sat_max":  None,
        "kh_sum":         None, "kh_avg":         None,
        "kh_min":         None, "kh_max":         None,
        "source_las":                None,
        "source_sodir_wellbores":    None,
        "source_sodir_stratigraphy": None,
    }


def _apply_canonical_names(rows: list, well_overrides: pd.DataFrame) -> list:
    """
    Rename well_name in LAS-derived rows to their canonical production name.

    Some LAS files carry a sidetrack suffix (e.g. 'HT2') that differs from
    the name used in production data.  well_overrides.csv can specify a
    canonical_name to bridge this gap.  Renaming happens before stub
    creation so the LAS row absorbs the correct production-side identity and
    no duplicate empty stub is created for the same physical well.
    """
    if "canonical_name" not in well_overrides.columns:
        return rows
    overrides = (
        well_overrides[well_overrides["canonical_name"].notna()]
        .set_index("well_name")["canonical_name"]
        .str.strip()
        .to_dict()
    )
    for row in rows:
        name = (row.get("well_name") or "").strip()
        if name in overrides:
            row["well_name"] = overrides[name]
    return rows


def _make_production_stubs(field: str, production: pd.DataFrame, existing_well_names: set) -> list:
    """
    Create skeleton metadata rows for production wells that have no LAS file.

    All petrophysical fields are None — they will remain empty in the output.
    SODIR and production fields are filled by the existing join functions that
    run immediately after this step in run_field().

    Parameters
    ----------
    field              : field name string
    production         : raw (uncleaned) production DataFrame
    existing_well_names: well names already parsed from LAS files

    Returns
    -------
    list of dicts, one per missing well, using the same schema as summarize_well()
    """
    prod_clean = clean_production(production)
    prod_wells = set(prod_clean["well_name"].dropna().unique())
    missing    = prod_wells - existing_well_names

    stubs = []
    for well_name in sorted(missing):
        stub = _empty_stub(well_name, field)
        stub["notes"] = "No LAS data — production-only well"
        stubs.append(stub)

    return stubs


def _load_reference_tables(data_dir: Path, llm_metadata_csv: Path) -> dict:
    """Load all SODIR reference tables and return as a dict.

    field_reservoir_properties.csv and well_overrides.csv fall back to the
    defaults shipped with the package if they are absent from the data directory.
    """
    ref_dir = data_dir / "raw" / "reference"

    def _load_with_fallback(filename: str, default: Path) -> "pd.DataFrame":
        path = ref_dir / filename
        if path.exists():
            return read_csv(path)
        print(f"  WARNING: {filename} not found in {ref_dir} — using package default")
        return read_csv(default)

    def _load_optional(filename: str) -> "pd.DataFrame":
        path = ref_dir / filename
        if path.exists():
            return read_csv(path)
        return pd.DataFrame()

    return {
        "sodir_wellbores": read_csv(ref_dir / "sodir_development_wellbores.csv"),
        "sodir_strat_wb":  _load_optional("sodir_stratigraphy_wellbore.csv"),
        "sodir_strat_ov":  _load_optional("sodir_stratigraphy_overview.csv"),
        "sodir_field_status": read_csv(ref_dir / "sodir_field_status.csv"),
        "field_reservoir": _load_with_fallback(
            "field_reservoir_properties.csv", _DEFAULT_FIELD_RESERVOIR
        ),
        "well_overrides":  _load_with_fallback(
            "well_overrides.csv", _DEFAULT_WELL_OVERRIDES
        ),
        "llm_metadata": read_csv(llm_metadata_csv) if llm_metadata_csv.exists() else pd.DataFrame(),
    }


def _enrich_rows(rows: list, refs: dict, production) -> list:
    """Run all enrichment joins on a list of metadata rows."""
    print("  [1/7] SODIR wellbore info ...")
    rows = join_wellbore_info(rows, refs["sodir_wellbores"])

    print("  [2/7] SODIR stratigraphy ...")
    rows = join_stratigraphy(rows, refs["sodir_strat_wb"], refs["sodir_strat_ov"])

    print("  [3/7] Field reservoir properties (fallback) ...")
    rows = join_field_reservoir(rows, refs["field_reservoir"])

    print("  [4/7] Well overrides ...")
    rows = join_overrides(rows, refs["well_overrides"])

    if not refs["llm_metadata"].empty:
        print("  [5/7] LLM metadata ...")
        rows = join_llm_metadata(rows, refs["llm_metadata"], refs["well_overrides"])
    else:
        print("  [5/7] LLM metadata skipped (no metadata_llm.csv)")

    if production is not None:
        print("  [6/7] Production status and cumulative volumes ...")
        rows = join_production_status(rows, production)
    else:
        print("  [6/7] Production join skipped (no data)")

    print("  [7/7] Field producing date and relative well age ...")
    rows = join_field_producing_date_and_age(rows, refs["sodir_field_status"])

    return rows


def _load_ncs_production(data_dir: Path):
    """
    Load all NCS-wide production CSVs from raw/production/ncs/.
    Returns None if the folder is missing or empty.
    """
    ncs_dir  = data_dir / "raw" / "production" / "ncs"
    ncs_csvs = sorted(ncs_dir.glob("*.csv")) if ncs_dir.exists() else []
    if not ncs_csvs:
        return None
    return pd.concat(
        [read_csv(p) for p in ncs_csvs], ignore_index=True
    )


def _parse_las_files(las_paths: list, aliases: dict, ranges: dict, field: str) -> tuple:
    """
    Parse a list of LAS paths. Returns (rows, failed_names).
    field is set on each row dict.
    """
    rows   = []
    failed = []
    for las_path in las_paths:
        print(f"  {las_path.name} ...", end=" ", flush=True)
        try:
            las    = read_las(las_path)
            header = parse_las_header(las, las_path)
            curves = parse_las_curves(las, aliases=aliases)
            curves = drop_empty_rows(curves)
            curves = filter_outliers(curves, ranges, lithology=None)
            row    = summarize_well(header, curves)
            row["field"] = field
            rows.append(row)
            print(f"OK  ({len(curves):,} depth rows)")
        except Exception as exc:
            failed.append(las_path.name)
            print(f"FAILED — {exc}", file=sys.stderr)
    return rows, failed


# ---------------------------------------------------------------------------
# Master pipeline  (all NCS wells)
# ---------------------------------------------------------------------------

def run_master(args: argparse.Namespace) -> None:
    """
    Build master_metadata.csv covering every NCS production well.

    Wells that have LAS files in raw/metadata/{field}/las/ get full
    petrophysical statistics.  All remaining NCS wells get stub rows
    enriched with SODIR wellbore info, stratigraphy, and production data.

    To add petrophysics for a new field, drop its LAS files into
    raw/metadata/{field}/las/ and re-run --master.

    Output
    ------
    processed/master_metadata.csv  — one row per NCS production well
    """
    data_dir = args.data_dir
    print(f"\n{'='*60}")
    print("  MASTER NCS METADATA")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # 1. Load all NCS production data
    # ------------------------------------------------------------------
    print("\nLoading NCS production data ...")
    all_prod = _load_ncs_production(data_dir)

    if all_prod is None:
        print(
            f"ERROR: no NCS CSVs found in {data_dir / 'raw' / 'production' / 'ncs'}",
            file=sys.stderr,
        )
        sys.exit(1)

    # Build unique (well_name, field) from production — field stored lowercase
    prod_index = (
        all_prod[["name", "field"]]
        .dropna(subset=["name"])
        .drop_duplicates()
        .rename(columns={"name": "well_name"})
        .assign(
            well_name=lambda df: df["well_name"].str.strip(),
            field=lambda df: df["field"].str.strip().str.lower(),
        )
    )
    print(
        f"  {len(prod_index):,} unique wells across "
        f"{prod_index['field'].nunique()} fields"
    )

    # ------------------------------------------------------------------
    # 2. Load configuration and reference tables
    # ------------------------------------------------------------------
    ranges  = load_ranges(args.config)
    aliases = load_aliases(args.aliases)
    refs    = _load_reference_tables(data_dir, args.llm_metadata_csv)
    lithology_cats   = load_categories(_DEFAULT_LITHOLOGY_CATS)
    environment_cats = load_categories(_DEFAULT_ENVIRONMENT_CATS)

    # ------------------------------------------------------------------
    # 3. Parse all available LAS files across all field folders
    # ------------------------------------------------------------------
    meta_root = data_dir / "raw" / "metadata"
    rows      = []
    failed    = []

    if meta_root.exists():
        # Group LAS files by field folder
        field_dirs = sorted(
            d for d in meta_root.iterdir()
            if d.is_dir() and list((d / "las").glob("*.LAS") if (d / "las").exists() else [])
        )
        total_las = sum(
            len(list((d / "las").glob("*.LAS"))) for d in field_dirs
        )
        print(f"\nParsing {total_las} LAS file(s) from {len(field_dirs)} field folder(s):")

        for field_dir in field_dirs:
            field     = field_dir.name.lower()
            las_paths = sorted((field_dir / "las").glob("*.LAS"))
            print(f"\n  [{field.upper()}]")
            field_rows, field_failed = _parse_las_files(las_paths, aliases, ranges, field)
            rows   += field_rows
            failed += field_failed
    else:
        print(f"\nWARNING: {meta_root} not found — no LAS data will be included")

    if failed:
        print(f"\nWARNING: {len(failed)} LAS file(s) failed parsing: {', '.join(failed)}")

    # ------------------------------------------------------------------
    # 4. Apply canonical name overrides before stub creation
    # ------------------------------------------------------------------
    rows = _apply_canonical_names(rows, refs["well_overrides"])

    # ------------------------------------------------------------------
    # 5. Create stubs for every NCS well that has no LAS file
    # ------------------------------------------------------------------
    las_well_names = {r["well_name"] for r in rows}
    stubs          = []

    for _, pr in prod_index.iterrows():
        if pr["well_name"] not in las_well_names:
            stubs.append(_empty_stub(pr["well_name"], pr["field"]))

    print(
        f"\n{len(rows)} LAS wells + {len(stubs)} production-only stubs "
        f"= {len(rows) + len(stubs)} total wells"
    )
    rows = rows + stubs

    # ------------------------------------------------------------------
    # 6. Enrich all rows
    # ------------------------------------------------------------------
    print("\nRunning production QC ...")
    prod_for_qc = add_content_from_sodir(
        clean_production(all_prod),
        refs["sodir_wellbores"],
    )
    prod_qc, qc_summary = clean_production_with_qc(prod_for_qc)
    flagged_wellbores = summarize_flagged_wellbores(prod_qc)
    prod_clean, removed_summary = remove_flagged_wellbores(prod_qc)
    print(
        f"  QC flagged {len(flagged_wellbores):,} wellbores "
        f"and removed {len(removed_summary):,} wellbores from production"
    )

    print("\nEnriching all wells:")
    rows = _enrich_rows(rows, refs, prod_clean)

    # ------------------------------------------------------------------
    # 6b. Normalise verbose lithology / depositional environment strings
    #     to canonical category labels defined in the yaml config files
    # ------------------------------------------------------------------
    print("  Normalising lithology and depositional environment categories ...")
    for row in rows:
        row["reservoir_lithology"] = normalise_by_keywords(
            row.get("reservoir_lithology"), lithology_cats
        )
        row["depositional_environment"] = normalise_by_keywords(
            row.get("depositional_environment"), environment_cats
        )

    # ------------------------------------------------------------------
    # 7. Write output
    # ------------------------------------------------------------------
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print()
    write_metadata(rows, args.output_dir / "master_metadata.csv")

    flagged_wellbores.to_csv(args.output_dir / "qc_flagged_wellbores.csv", index=False)
    removed_summary.to_csv(args.output_dir / "removed_flagged_wellbores_from_production.csv", index=False)
    pd.DataFrame([qc_summary]).to_csv(args.output_dir / "qc_monthly_summary.csv", index=False)

    prod_output = args.output_dir / "master_production_monthly.csv"
    prod_clean.to_csv(prod_output, index=False)
    print(f"Saved {len(prod_clean):,} production rows → {prod_output}")

    print("\nExtending production for closed wells ...")
    extended = extend_cumulative_production(
        prod_clean,
        refs["sodir_wellbores"],
        verbose=True,
    )
    extended_output = args.output_dir / "master_production_monthly_extended.csv"
    extended.to_csv(extended_output, index=False)
    print(f"Saved {len(extended):,} extended production rows → {extended_output}")
    print("Done — master metadata.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    run_master(args)


if __name__ == "__main__":
    main()
