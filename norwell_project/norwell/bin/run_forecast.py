#!/usr/bin/env python3
"""
norwell forecast pipeline.

Loads master_metadata.csv and master_production_monthly.csv, applies hard
filters to build an analogue pool, then aligns production histories and builds
P10/P50/P90 forecast envelopes with equal weighting.

Usage:

    python -m norwell.bin.run_forecast
    python -m norwell.bin.run_forecast --field maria
"""
import argparse
import sys
from pathlib import Path

from norwell.input.read_tables import read_csv
from norwell.forecast.build_envelope import (
    align_production,
    build_envelope,
    build_cumulative_envelope,
)

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
_PROJECT_DIR    = Path(__file__).resolve().parents[2]
_PLAYGROUND_DIR = _PROJECT_DIR.parent

DEFAULT_DATA_DIR   = _PLAYGROUND_DIR / "norwell_data"
DEFAULT_OUTPUT_DIR = _PLAYGROUND_DIR / "norwell_data" / "processed"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score analogues and build P10/P50/P90 forecast from master data."
    )
    p.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_DIR,
        help=f"Root data directory (default: {DEFAULT_DATA_DIR})",
    )
    p.add_argument(
        "--field", type=str, default=None,
        help="Filter analogue pool to a specific field (optional)",
    )
    p.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    p.add_argument(
        "--n-analogues", type=int, default=None,
        help="Number of top analogues to use (default: all)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("norwell forecast pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load master files
    # ------------------------------------------------------------------
    master_meta_path = args.output_dir / "master_metadata.csv"
    master_prod_path = args.output_dir / "master_production_monthly.csv"

    if not master_meta_path.exists():
        print(f"ERROR: {master_meta_path} not found.\n"
              "Run: python -m norwell.bin.run_pipeline", file=sys.stderr)
        sys.exit(1)
    if not master_prod_path.exists():
        print(f"ERROR: {master_prod_path} not found.\n"
              "Run: python -m norwell.bin.run_pipeline", file=sys.stderr)
        sys.exit(1)

    metadata   = read_csv(master_meta_path)
    production = read_csv(master_prod_path)
    print(f"Loaded {len(metadata):,} wells from master_metadata.csv")
    print(f"Loaded {len(production):,} production rows from master_production_monthly.csv")

    # ------------------------------------------------------------------
    # 2. Optionally filter to a single field
    # ------------------------------------------------------------------
    field = args.field.lower() if args.field else None
    if field:
        metadata = metadata[metadata["field"] == field].copy()
        if metadata.empty:
            print(f"ERROR: no wells found for field '{field}'", file=sys.stderr)
            sys.exit(1)
        print(f"Filtered to field '{field}': {len(metadata)} wells")

    # Determine output subdirectory
    output_subdir = args.output_dir / field if field else args.output_dir / "forecast"
    output_subdir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 3. Build equal-weight pool (hard filters already applied above)
    # ------------------------------------------------------------------
    pool = metadata[["well_name"]].copy().reset_index(drop=True)
    pool["rank"]             = range(1, len(pool) + 1)
    pool["similarity_score"] = 1.0
    print(f"\nAnalogue pool: {len(pool)} wells (equal weighting)")

    pool_path = output_subdir / "analogues.csv"
    pool.to_csv(pool_path, index=False)
    print(f"Saved pool → {pool_path}")

    # ------------------------------------------------------------------
    # 4. Align production and build envelope
    # ------------------------------------------------------------------
    if production.empty:
        print("\nWARNING: no production data — skipping forecast envelope")
        return

    print("\nAligning production histories ...")
    aligned = align_production(pool, production, n_analogues=args.n_analogues)

    if aligned.empty:
        print("WARNING: no aligned production data — cannot build envelope")
        return

    aligned_path = output_subdir / "production_aligned.csv"
    aligned.to_csv(aligned_path, index=False)
    print(f"Saved {len(aligned)} aligned rows → {aligned_path}")

    print("Building P10/P50/P90 envelope ...")
    envelope   = build_envelope(aligned)
    cumulative = build_cumulative_envelope(aligned)

    envelope_path   = output_subdir / "forecast_envelope.csv"
    cumulative_path = output_subdir / "forecast_cumulative.csv"
    envelope.to_csv(envelope_path, index=False)
    cumulative.to_csv(cumulative_path, index=False)
    print(f"Saved rate envelope       → {envelope_path}")
    print(f"Saved cumulative envelope → {cumulative_path}")

    # ------------------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("Forecast summary")
    print(f"{'='*60}")
    print(f"  Analogues used:    {envelope['n_wells'].iloc[0]}")
    print(f"  Forecast months:   {len(envelope)}")
    if len(envelope) > 0:
        last     = envelope.iloc[-1]
        cum_last = cumulative.iloc[-1]
        print(f"  Month {int(last['month_num'])} rates (Sm³/mo):")
        print(f"    P10 (optimistic):  {last['p10']:,.0f}")
        print(f"    P50 (base case):   {last['p50']:,.0f}")
        print(f"    P90 (pessimistic): {last['p90']:,.0f}")
        print(f"  Cumulative recovery (Sm³):")
        print(f"    P10: {cum_last['p10']:,.0f}")
        print(f"    P50: {cum_last['p50']:,.0f}")
        print(f"    P90: {cum_last['p90']:,.0f}")

    print("\nDone.")


if __name__ == "__main__":
    main()
