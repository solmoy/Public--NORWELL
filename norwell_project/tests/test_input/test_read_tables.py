import tempfile
from pathlib import Path

import pandas as pd
import pytest
import yaml

from norwell.input.read_tables import read_csv, load_ranges, load_aliases

# Path to the real config used by the pipeline
_CONFIG_DIR = (
    Path(__file__).parent.parent.parent
    / "examples/02_metadata_extraction/config"
)
REAL_RANGES  = _CONFIG_DIR / "petrophysical_ranges.yaml"
REAL_ALIASES = _CONFIG_DIR / "curve_aliases.yaml"


class TestReadCsv:
    def test_returns_dataframe(self, tmp_path):
        csv = tmp_path / "test.csv"
        csv.write_text("a,b\n1,2\n3,4\n")
        result = read_csv(csv)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["a", "b"]
        assert len(result) == 2

    def test_numeric_values_parsed(self, tmp_path):
        csv = tmp_path / "test.csv"
        csv.write_text("value\n1.5\n2.5\n")
        result = read_csv(csv)
        assert result["value"].dtype in [float, "float64"]


class TestLoadRanges:
    def test_returns_dict(self):
        result = load_ranges(REAL_RANGES)
        assert isinstance(result, dict)

    def test_has_default_section(self):
        result = load_ranges(REAL_RANGES)
        assert "default" in result

    def test_default_has_permeability_bounds(self):
        result = load_ranges(REAL_RANGES)
        perm = result["default"]["permeability_mD"]
        assert "min" in perm and "max" in perm
        assert perm["min"] >= 0
        assert perm["max"] > perm["min"]


class TestLoadAliases:
    def test_returns_dict(self):
        result = load_aliases(REAL_ALIASES)
        assert isinstance(result, dict)

    def test_perm_mnemonic_mapped(self):
        result = load_aliases(REAL_ALIASES)
        assert result["PERM"] == "permeability_mD"

    def test_kh_mnemonic_mapped(self):
        result = load_aliases(REAL_ALIASES)
        assert result["KH"] == "permeability_mD"

    def test_first_mnemonic_wins_on_collision(self, tmp_path):
        # If two standard names claim the same mnemonic, first one wins
        yaml_file = tmp_path / "aliases.yaml"
        yaml_file.write_text("porosity_effective:\n  - PHI\nporosity_total:\n  - PHI\n")
        result = load_aliases(yaml_file)
        assert result["PHI"] == "porosity_effective"
