"""
sort_las_by_field.py — Sort LAS files into field-named subdirectories.

Reads the FLD (or FIEL) mnemonic from each LAS file header and moves it to:

    <output-dir>/<field_name>/las/<filename>.LAS

Usage
-----
    python -m norwell.bin.sort_las_by_field --source /path/to/unsorted/las
    python -m norwell.bin.sort_las_by_field --source /path/to/unsorted/las --output-dir /path/to/metadata
    python -m norwell.bin.sort_las_by_field --source /path/to/unsorted/las --copy   # keep originals

Defaults
--------
    --output-dir  norwell_data/raw/metadata/
    --fallback    unknown  (field name used when FLD is missing/blank)
"""

import argparse
import shutil
import sys
from pathlib import Path

import lasio

# ── Defaults ─────────────────────────────────────────────────────────────────

_BIN_DIR   = Path(__file__).parent
_PROJECT   = _BIN_DIR.parents[1]               # norwell_project/
_PLAYGROUND = _PROJECT.parent                   # DeaSol_playground/
_DEFAULT_OUTPUT = _PLAYGROUND / "norwell_data" / "raw" / "metadata"

_FIELD_MNEMONICS = ("FLD", "FIEL", "FIELD")     # tried in order


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_field_name(las_path: Path, fallback: str) -> str:
    """Return the field name from the LAS well-header, or *fallback* if absent."""
    try:
        las = lasio.read(str(las_path), ignore_header_errors=True)
    except Exception as exc:
        print(f"  [WARN] Could not read {las_path.name}: {exc}")
        return fallback

    for mnemonic in _FIELD_MNEMONICS:
        try:
            value = las.well[mnemonic].value
            if value and str(value).strip():
                return str(value).strip()
        except KeyError:
            continue

    return fallback


def _safe_field_name(raw: str) -> str:
    """Lower-case, replace spaces/slashes with underscores — safe for directory names."""
    return raw.lower().replace(" ", "_").replace("/", "_")


# ── Main ─────────────────────────────────────────────────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Sort LAS files into field subdirectories based on the FLD header mnemonic."
    )
    parser.add_argument(
        "--source", required=True, type=Path,
        help="Directory containing unsorted LAS files (searched recursively).",
    )
    parser.add_argument(
        "--output-dir", default=_DEFAULT_OUTPUT, type=Path,
        help=f"Base output directory.  Files land in <output-dir>/<field>/las/  "
             f"(default: {_DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--copy", action="store_true",
        help="Copy files instead of moving them (keeps originals in --source).",
    )
    parser.add_argument(
        "--fallback", default="unknown",
        help="Field name to use when FLD mnemonic is missing or blank (default: unknown).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print what would happen without touching any files.",
    )
    args = parser.parse_args(argv)

    source: Path = args.source.resolve()
    output_base: Path = args.output_dir.resolve()

    if not source.exists():
        print(f"ERROR: Source directory does not exist: {source}", file=sys.stderr)
        sys.exit(1)

    las_files = sorted(source.rglob("*.LAS")) + sorted(source.rglob("*.las"))
    if not las_files:
        print(f"No LAS files found under {source}")
        return

    print(f"Found {len(las_files)} LAS file(s) in {source}")
    print(f"Output base: {output_base}")
    print(f"Mode: {'copy' if args.copy else 'move'}{'  [DRY RUN]' if args.dry_run else ''}")
    print()

    counts: dict[str, int] = {}
    skipped = 0

    for las_path in las_files:
        raw_field = _read_field_name(las_path, args.fallback)
        field_dir = _safe_field_name(raw_field)
        dest_dir  = output_base / field_dir / "las"
        dest_path = dest_dir / las_path.name

        # Skip if file already lives at its destination
        if las_path.resolve() == dest_path.resolve():
            print(f"  [SKIP] {las_path.name}  (already in {dest_dir.relative_to(output_base)})")
            skipped += 1
            continue

        action = "COPY" if args.copy else "MOVE"
        print(f"  [{action}] {las_path.name}  →  {dest_dir.relative_to(output_base)}/  (FLD={raw_field!r})")

        if not args.dry_run:
            dest_dir.mkdir(parents=True, exist_ok=True)
            if args.copy:
                shutil.copy2(las_path, dest_path)
            else:
                shutil.move(str(las_path), dest_path)

        counts[field_dir] = counts.get(field_dir, 0) + 1

    print()
    print("── Summary ──────────────────────────────────────────────────────")
    for field_dir, n in sorted(counts.items()):
        print(f"  {field_dir:30s}  {n:>4} file(s)")
    if skipped:
        print(f"  {'(already in place)':30s}  {skipped:>4} file(s)")
    total = sum(counts.values())
    print(f"  {'TOTAL':30s}  {total:>4} file(s){'  (dry run — nothing moved)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()
