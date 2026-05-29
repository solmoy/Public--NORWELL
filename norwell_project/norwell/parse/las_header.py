import re
from pathlib import Path

import lasio


def _get(las: lasio.LASFile, mnem: str):
    """Return the value for a header mnemonic, or None if not present."""
    try:
        return las.well[mnem].value
    except KeyError:
        return None


def _well_name(las: lasio.LASFile) -> "str | None":
    """
    Return the canonical wellbore name for a LAS file.

    Prefers WBN (Wellbore Name) which includes the full designation
    (e.g. '6406/2-R-1 H', '6406/2-R-1 HT2').  Falls back to WELL,
    cleaning any leading country prefix (NO_) and underscore separators
    so that 'NO_6506/11-P-1_H' becomes '6506/11-P-1 H'.
    """
    wbn = _get(las, "WBN")
    if wbn:
        return str(wbn).strip()

    well = _get(las, "WELL")
    if not well:
        return None
    well = str(well).strip()
    # Strip leading 2-letter country code + underscore (e.g. NO_)
    well = re.sub(r'^[A-Z]{2}_', '', well)
    # Convert remaining underscores to spaces (_H → ' H')
    well = well.replace('_', ' ')
    return well.strip() or None


def parse_las_header(las: lasio.LASFile, source_file: Path) -> dict:
    """
    Extract well metadata from a LAS file header.

    Returns a flat dict with one row worth of metadata,
    suitable for building a master_metadata table.
    """
    return {
        "source_file":   source_file.name,
        "well_name":     _well_name(las),
        "field":         _get(las, "FLD"),
        "company":       _get(las, "COMP"),
        "contractor":    _get(las, "SRVC"),
        "uwi":           _get(las, "UWI"),
        "latitude":      _get(las, "LATI"),
        "longitude":     _get(las, "LONG"),
        "x_coord":       _get(las, "XCOORD"),
        "y_coord":       _get(las, "YCOORD"),
        "depth_start_m": _get(las, "STRT"),
        "depth_stop_m":  _get(las, "STOP"),
        "kb_elevation_m":_get(las, "KB"),
        "gl_elevation_m":_get(las, "GL"),
        "las_date":      _get(las, "DATE"),
    }
