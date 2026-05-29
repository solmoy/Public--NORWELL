from pathlib import Path


def discover_files(raw_dir: Path) -> dict:
    """
    Discover all raw data files under raw_dir, organised by field and type.

    Expected directory layout::

        raw_dir/
          metadata/
            {field}/
              las/    *.LAS
              pdf/    *.PDF
              asc/    *.ASC
              dlis/   *.DLIS
          production/
            {field}/  *.csv, *.xlsx
          reference/  *.csv, *.xlsx

    Fields are discovered automatically from any subdirectory found under
    raw_dir/metadata/ or raw_dir/production/.  Empty field directories are
    included so they appear in the summary even before data arrives.

    Parameters
    ----------
    raw_dir : Path
        Root of the raw data tree (e.g. norwell_data/raw/).

    Returns
    -------
    dict with structure::

        {
            "fields": {
                "maria": {
                    "metadata": {"las": [...], "pdf": [...], "excel": [...], "other": [...]},
                    "production": {"csv": [...], "excel": [...]},
                },
                "kristin": { ... },
                ...
            },
            "reference": {
                "csv": [...],
                "excel": [...],
            },
        }

    All values are sorted lists of Path objects.
    """
    metadata_root   = raw_dir / "metadata"
    production_root = raw_dir / "production"
    reference_dir   = raw_dir / "reference"

    # Collect all field names from both metadata/ and production/ subdirs
    fields = set()
    for root in (metadata_root, production_root):
        if root.exists():
            fields |= {d.name for d in root.iterdir() if d.is_dir()}

    def _glob(directory: Path, *extensions) -> list:
        """Case-insensitive recursive glob for one or more extensions."""
        files = []
        if directory.exists():
            for ext in extensions:
                files += directory.rglob(f"*{ext.upper()}")
                files += directory.rglob(f"*{ext.lower()}")
        return sorted(set(files))

    result = {"fields": {}, "reference": {}}

    for field in sorted(fields):
        meta_dir = metadata_root / field
        prod_dir = production_root / field

        result["fields"][field] = {
            "metadata": {
                "las":   _glob(meta_dir, ".LAS"),
                "pdf":   _glob(meta_dir, ".PDF"),
                "excel": _glob(meta_dir, ".XLSX"),
                "other": _glob(meta_dir, ".ASC", ".DLIS"),
            },
            "production": {
                "csv":   _glob(prod_dir, ".CSV"),
                "excel": _glob(prod_dir, ".XLSX"),
            },
        }

    result["reference"] = {
        "csv":   sorted(reference_dir.glob("*.csv")) if reference_dir.exists() else [],
        "excel": sorted(reference_dir.glob("*.xlsx")) if reference_dir.exists() else [],
    }

    return result


def summary(discovery: dict) -> None:
    """
    Print a human-readable summary of a discover_files() result.
    """
    print("Fields discovered:")
    for field, sections in discovery["fields"].items():
        meta = sections["metadata"]
        prod = sections["production"]
        print(f"  {field}")
        print(f"    metadata  : {len(meta['las'])} LAS, {len(meta['pdf'])} PDF, {len(meta['other'])} other")
        print(f"    production: {len(prod['csv'])} CSV")

    ref = discovery["reference"]
    print(f"Reference : {len(ref['csv'])} CSV")
