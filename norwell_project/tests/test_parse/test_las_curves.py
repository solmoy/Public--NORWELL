from pathlib import Path

import pandas as pd
import pytest

from norwell.input.read_las import read_las
from norwell.parse.las_curves import parse_las_curves

FIXTURE = Path(__file__).parent.parent / "fixtures" / "sample_las.las"
FIXTURE_KH = Path(__file__).parent.parent / "fixtures" / "sample_las_with_kh.las"


@pytest.fixture
def las():
    return read_las(FIXTURE)


@pytest.fixture
def curves(las):
    return parse_las_curves(las)


class TestParseLasCurves:
    def test_returns_dataframe(self, curves):
        assert isinstance(curves, pd.DataFrame)

    def test_index_is_depth_m(self, curves):
        assert curves.index.name == "depth_m"

    def test_resflag_rows_excluded(self, curves):
        # Sample has 5 rows; row at 2002.0 has RESFLAG=0 — should be removed
        assert 2002.0 not in curves.index

    def test_resflag_column_not_in_output(self, curves):
        assert "RESFLAG" not in curves.columns

    def test_null_sentinel_replaced_with_nan(self, curves):
        # Row at depth 2001.0 had PERM=-999 (null sentinel) — should be NaN
        assert pd.isna(curves.loc[2001.0, "permeability_mD"])

    def test_non_positive_perm_set_to_nan(self, curves):
        # Row at depth 2001.5 had PERM=-5 — physically impossible, should be NaN
        assert pd.isna(curves.loc[2001.5, "permeability_mD"])

    def test_valid_perm_preserved(self, curves):
        # Row at 2000.0 had PERM=100 — should be kept
        assert curves.loc[2000.0, "permeability_mD"] == pytest.approx(100.0)

    def test_columns_renamed_to_standard_names(self, curves):
        assert "permeability_mD" in curves.columns
        assert "porosity_effective" in curves.columns
        assert "porosity_total" in curves.columns
        assert "water_saturation" in curves.columns

    def test_original_mnemonics_not_in_output(self, curves):
        for mnem in ["PERM", "PHIE", "PHIT", "SW"]:
            assert mnem not in curves.columns

    def test_row_count_after_filtering(self, curves):
        # 5 rows in fixture, 1 excluded by RESFLAG=0 → 4 rows
        assert len(curves) == 4

    def test_kh_not_in_output_when_absent(self, curves):
        assert "kh_mDm" not in curves.columns


class TestParseLasCurvesWithKH:
    @pytest.fixture
    def las_kh(self):
        return read_las(FIXTURE_KH)

    @pytest.fixture
    def curves_kh(self, las_kh):
        return parse_las_curves(las_kh)

    def test_kh_column_absent(self, curves_kh):
        assert "kh_mDm" not in curves_kh.columns

    def test_perm_column_present(self, curves_kh):
        assert "permeability_mD" in curves_kh.columns

    def test_kh_only_alias_maps_to_permeability(self, las_kh):
        result = parse_las_curves(las_kh, aliases={"KH": "permeability_mD"})
        assert result.loc[2000.0, "permeability_mD"] == pytest.approx(50.0)
        assert result.loc[2000.5, "permeability_mD"] == pytest.approx(100.0)


class TestParseLasCurvesWithCustomAliases:
    def test_custom_aliases_override_defaults(self):
        # Only map PERM — other curves should be absent
        las = read_las(FIXTURE)
        custom = {"PERM": "permeability_mD"}
        result = parse_las_curves(las, aliases=custom)
        assert "permeability_mD" in result.columns
        assert "porosity_effective" not in result.columns

    def test_aliases_from_yaml(self):
        from norwell.input.read_tables import load_aliases
        aliases_path = (
            Path(__file__).parent.parent.parent
            / "examples/02_metadata_extraction/config/curve_aliases.yaml"
        )
        aliases = load_aliases(aliases_path)
        las = read_las(FIXTURE)
        result = parse_las_curves(las, aliases=aliases)
        assert "permeability_mD" in result.columns
        assert "porosity_effective" in result.columns


class TestPorosityFallback:
    """When a file has PHIT but no PHIE, porosity_effective should fall back to
    porosity_total so both columns are always present in the output."""

    def test_phit_only_produces_porosity_effective(self):
        # Aliases that map only PHIT (no PHIE entry) → simulate a PHIT-only file
        las = read_las(FIXTURE)
        phit_only_aliases = {
            "PERM": "permeability_mD",
            "PHIT": "porosity_total",
            "SW":   "water_saturation",
        }
        result = parse_las_curves(las, aliases=phit_only_aliases)
        assert "porosity_total" in result.columns
        assert "porosity_effective" in result.columns

    def test_phit_fallback_values_equal_total(self):
        las = read_las(FIXTURE)
        phit_only_aliases = {
            "PERM": "permeability_mD",
            "PHIT": "porosity_total",
            "SW":   "water_saturation",
        }
        result = parse_las_curves(las, aliases=phit_only_aliases)
        pd.testing.assert_series_equal(
            result["porosity_effective"].reset_index(drop=True),
            result["porosity_total"].reset_index(drop=True),
            check_names=False,
        )

    def test_phie_takes_priority_when_both_present(self):
        # Default aliases have both PHIE and PHIT — effective should use PHIE values
        las = read_las(FIXTURE)
        result = parse_las_curves(las)  # uses _DEFAULT_ALIASES
        # PHIE and PHIT differ in the fixture (e.g. 0.20 vs 0.22 at depth 2000.0)
        assert result["porosity_effective"].iloc[0] != result["porosity_total"].iloc[0]
